#include "PatternTritonNPUToD2M.h"

#include <optional>

#include "llvm/Support/Debug.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "npu/include/Dialect/TritonTenstorrent/IR/Attributes.h"

#include "ttmlir/Dialect/D2M/IR/D2M.h"
#include "ttmlir/Dialect/D2M/IR/D2MGenericRegionOps.h"
#include "ttmlir/Dialect/D2M/IR/D2MOps.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineMap.h"

namespace mlir {
using namespace tt;
namespace triton {
namespace npu {
namespace experimental {

#define DEBUG_TYPE "convert-triton-npu-to-d2m"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

// Maps a ReduceOp's single combiner to the corresponding D2M tile reduce kind.
enum class ReduceKind { SumFloat, MaxFloat, SumInt, MaxInt };

/// Classify the given `ReduceOp` by the single combiner operation in its body.
/// Returns a `ReduceKind` if the operation is supported by Tenstorrent
/// `d2m.tile_reduce_*` operations, or `std::nullopt` otherwise.
static std::optional<ReduceKind> classifyReduceOp(triton::ReduceOp op,
                                                  Type elemType) {
  Operation *combiner = op.getSingleCombiner();
  if (!combiner)
    return std::nullopt;
  if (isa<FloatType>(elemType)) {
    if (isa<arith::AddFOp>(combiner))
      return ReduceKind::SumFloat;
    if (isa<arith::MaxNumFOp, arith::MaximumFOp>(combiner))
      return ReduceKind::MaxFloat;
  } else {
    if (isa<arith::AddIOp>(combiner))
      return ReduceKind::SumInt;
    if (isa<arith::MaxSIOp, arith::MaxUIOp>(combiner))
      return ReduceKind::MaxInt;
  }
  return std::nullopt;
}

/// Emit a constant value to initialize the output tile of a reduction, based on
/// the `ReduceKind`:
/// - `SumFloat` and `SumInt`: zero
/// - `MaxFloat`: negative infinity
/// - `MaxInt`: minimum representable integer
static Value initValue(OpBuilder &b, Location loc, ReduceKind reduceKind) {
  switch (reduceKind) {
  case ReduceKind::SumFloat:
    return b.create<arith::ConstantOp>(loc, b.getZeroAttr(b.getF32Type()))
        .getResult();
  case ReduceKind::SumInt:
    return b.create<arith::ConstantOp>(loc, b.getZeroAttr(b.getI32Type()))
        .getResult();
  case ReduceKind::MaxFloat:
    return b
        .create<arith::ConstantOp>(
            loc, b.getFloatAttr(b.getF32Type(),
                                -std::numeric_limits<float>::infinity()))
        .getResult();
  case ReduceKind::MaxInt:
    return b
        .create<arith::ConstantOp>(
            loc, b.getIntegerAttr(b.getI32Type(),
                                  std::numeric_limits<int32_t>::min()))
        .getResult();
  }
  llvm_unreachable("invalid ReduceKind");
}

/// The float tile reductions take a scaling tile; the integer ones lower via
/// `tile_sfpu_reduce_*`, which do not.
static bool needsScaler(ReduceKind reduceKind) {
  return reduceKind == ReduceKind::SumFloat ||
         reduceKind == ReduceKind::MaxFloat;
}

/// Emit a D2M tile reduction operation corresponding to the given `ReduceKind`.
/// This assumes we have already calculated the appropriate shapes for `srcTile`
/// and `dstTile` and the appropriate `reduceDimAttr` for the reduction axis.
///
/// `scalerTile` is the scaling tile B of the float reductions and must be null
/// for the integer ones.
///
/// Known reduction operations:
///   SumFloat -> d2m.tile_reduce_sum (with scaling tile B)
///   MaxFloat -> d2m.tile_reduce_max (with scaling tile B)
///   SumInt   -> d2m.tile_sfpu_reduce_sum
///   MaxInt   -> d2m.tile_sfpu_reduce_max
static Value reduceTile(OpBuilder &b, Location loc, Value srcTile,
                        Value scalerTile, Value dstTile,
                        d2m::ReduceDimAttr reduceDimAttr,
                        ReduceKind reduceKind) {
  assert(static_cast<bool>(scalerTile) == needsScaler(reduceKind) &&
         "scaling tile must be provided exactly for the float reductions");
  switch (reduceKind) {
  case ReduceKind::SumFloat:
    return d2m::TileReduceSumOp::create(b, loc, dstTile.getType(), srcTile,
                                        scalerTile, dstTile, reduceDimAttr)
        .getResult();
  case ReduceKind::MaxFloat:
    return d2m::TileReduceMaxOp::create(b, loc, dstTile.getType(), srcTile,
                                        scalerTile, dstTile, reduceDimAttr)
        .getResult();
  case ReduceKind::SumInt:
    return d2m::TileSFPUReduceSumOp::create(b, loc, dstTile.getType(), srcTile,
                                            dstTile, reduceDimAttr)
        .getResult();
  case ReduceKind::MaxInt:
    return d2m::TileSFPUReduceMaxOp::create(b, loc, dstTile.getType(), srcTile,
                                            dstTile, reduceDimAttr)
        .getResult();
  }
  llvm_unreachable("invalid ReduceKind");
}

/// A tile reduction leaves its result in the positions the reduction collapsed
/// onto -- a row, a column, or a single element -- not spread over the tile. So
/// every reduction is followed by the `tile_bcast` that spreads it back out,
/// mirroring the TTIRToD2M lowering.
static d2m::TileBcastType bcastTypeFor(d2m::ReduceDim reduceDim) {
  switch (reduceDim) {
  case d2m::ReduceDim::R:
    // R reduces the last dim (W), leaving one value per row in column 0;
    // replicate it across the columns.
    return d2m::TileBcastType::Col;
  case d2m::ReduceDim::C:
    // C reduces the second-to-last dim (H), leaving one value per column in
    // row 0; replicate it down the rows.
    return d2m::TileBcastType::Row;
  case d2m::ReduceDim::RC:
    return d2m::TileBcastType::Scalar;
  }
  llvm_unreachable("invalid ReduceDim");
}

/// Allocate an L1 buffer of `shape` tiles. Buffers built here become circular
/// buffers later in the pipeline, which the D2MToTTKernel reduce lowering
/// requires of the tiles it is handed: it traces each operand back to the CB
/// backing it.
static Value allocTileBuffer(OpBuilder &b, Location loc,
                             ArrayRef<int64_t> shape, ttcore::TileType tileType,
                             Attribute memorySpace) {
  auto cbLayout = ttcore::CBLayoutAttr::get(shape, tileType, /*buffers=*/2);
  auto memRefType = MemRefType::get(shape, tileType, cbLayout, memorySpace);
  return memref::AllocOp::create(b, loc, memRefType).getResult();
}

/// Fill every tile of `buffer` with `value`.
static void fillTileBuffer(OpBuilder &b, Location loc, Value buffer,
                           ttcore::TileType tileType, Value value) {
  auto rank =
      static_cast<int64_t>(cast<MemRefType>(buffer.getType()).getRank());
  linalg::GenericOp::create(
      b, loc,
      /*resultTypes=*/TypeRange{},
      /*inputs=*/ValueRange{},
      /*outputs=*/ValueRange{buffer},
      ArrayRef<AffineMap>{
          AffineMap::getMultiDimIdentityMap(rank, b.getContext())},
      SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
      [&](OpBuilder &nested, Location nestedLoc, ValueRange /*args*/) {
        Value tile = d2m::TileFillOp::create(nested, nestedLoc, tileType, value)
                         .getResult();
        linalg::YieldOp::create(nested, nestedLoc, tile);
      });
}

/// Convert `tt.reduce` operation to Tenstorrent `d2m.tile_reduce_*` operations.
/// See
/// https://triton-lang.org/main/python-api/triton.language.html#reduction-ops.
struct ConvertReduceOp : public OpConversionPattern<triton::ReduceOp> {
  using OpConversionPattern<triton::ReduceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();

    if (adaptor.getOperands().size() != 1)
      return rewriter.notifyMatchFailure(op, "expected single-operand reduce");

    int32_t axis = static_cast<int32_t>(op.getAxis());
    Value srcMemRef = adaptor.getOperands()[0];
    auto srcMemRefType = cast<MemRefType>(srcMemRef.getType());
    int64_t rank = srcMemRefType.getRank();
    auto tileType = cast<ttcore::TileType>(srcMemRefType.getElementType());

    auto reduceKind = classifyReduceOp(op, tileType.getElementType());
    if (!reduceKind)
      return rewriter.notifyMatchFailure(op, "unsupported reduce combiner");

    LDBG("ReduceOp: src=" << srcMemRefType << " axis=" << axis);

    // Map the Triton reduction axis to a D2M `ReduceDim` value (also see the
    // `TTIRToD2M::dimArgAsReduceDim` convention):
    // - RC: reduce both dimensions if we have a 1D tensor; values are striped
    // across the 2D tile
    // - R: reduce the last dimension (the "row" dimension in TTIR)
    // - C: reduce the second-to-last dimension (the "column" dimension in TTIR)
    assert(op.getSrcs().size() == 1);
    int64_t tensorRank =
        cast<RankedTensorType>(op.getSrcs()[0].getType()).getRank();
    LDBG("originalTensorRank=" << tensorRank);
    d2m::ReduceDim reduceDim;
    if (tensorRank == 1)
      reduceDim = d2m::ReduceDim::RC;
    else if (axis == tensorRank - 1)
      reduceDim = d2m::ReduceDim::R;
    else if (axis == tensorRank - 2)
      reduceDim = d2m::ReduceDim::C;
    else
      return rewriter.notifyMatchFailure(
          op, "only last two dims supported for tile-level reduce");

    // The scaling tile is indexed at [0, 0] for every step of the iteration, so
    // it needs a rank-2 indexing map; everything below assumes the rank-2 grids
    // the type converter produces.
    if (rank != 2)
      return rewriter.notifyMatchFailure(op, "expected a rank-2 tile grid");

    // Output shape: RC reduces within the tile so the grid shape is unchanged;
    // R/C collapse the reduced axis to one tile. Following TTIRToD2M, the axis
    // is kept rather than dropped so that grids stay rank-consistent.
    SmallVector<int64_t> outShape(srcMemRefType.getShape().begin(),
                                  srcMemRefType.getShape().end());
    if (reduceDim != d2m::ReduceDim::RC)
      outShape[axis] = 1;

    Attribute memorySpace = srcMemRefType.getMemorySpace();

    // The accumulator, seeded with the identity of the reduction: negative
    // infinity for `max` and zero for `sum`.
    Value accMemRef =
        allocTileBuffer(rewriter, loc, outShape, tileType, memorySpace);
    fillTileBuffer(rewriter, loc, accMemRef, tileType,
                   initValue(rewriter, loc, *reduceKind));

    // The float reductions scale as they go and take a tile of ones for it.
    // This has to be a buffer of its own rather than a `tile_fill` inside the
    // region below: D2MToTTKernel resolves the operand to the circular buffer
    // backing it, and a tile materialized inside the region has none.
    Value scalerMemRef;
    if (needsScaler(*reduceKind)) {
      scalerMemRef = allocTileBuffer(rewriter, loc, /*shape=*/{1, 1}, tileType,
                                     memorySpace);
      fillTileBuffer(rewriter, loc, scalerMemRef, tileType,
                     arith::ConstantOp::create(rewriter, loc,
                                               rewriter.getF32FloatAttr(1.0f))
                         .getResult());
    }

    // Build indexing maps and iterator types. For RC the grid iteration is
    // fully parallel (the within-tile reduction is encoded in reduceDim). For
    // R/C one grid dimension is a reduction iterator.
    AffineMap srcMap = AffineMap::getMultiDimIdentityMap(rank, ctx);
    AffineMap accMap;
    SmallVector<utils::IteratorType> iterTypes(rank,
                                               utils::IteratorType::parallel);
    if (reduceDim == d2m::ReduceDim::RC) {
      accMap = srcMap; // Same grid shape, no grid-level reduction.
    } else {
      SmallVector<AffineExpr> accExprs;
      for (int64_t i = 0; i < rank; ++i)
        accExprs.push_back(i == axis ? rewriter.getAffineConstantExpr(0)
                                     : getAffineDimExpr(i, ctx));
      accMap = AffineMap::get(rank, /*symbolCount=*/0, accExprs, ctx);
      iterTypes[axis] = utils::IteratorType::reduction;
    }

    SmallVector<Value> reduceInputs{srcMemRef};
    SmallVector<AffineMap> reduceMaps{srcMap};
    if (scalerMemRef) {
      AffineExpr zero = rewriter.getAffineConstantExpr(0);
      reduceInputs.push_back(scalerMemRef);
      reduceMaps.push_back(
          AffineMap::get(rank, /*symbolCount=*/0, {zero, zero}, ctx));
    }
    reduceMaps.push_back(accMap);

    linalg::GenericOp::create(
        rewriter, loc,
        /*resultTypes=*/TypeRange{},
        /*inputs=*/reduceInputs,
        /*outputs=*/ValueRange{accMemRef}, reduceMaps, iterTypes,
        [&](OpBuilder &b, Location innerLoc, ValueRange args) {
          // args = [src tile (A), scaling tile (B) if any, acc tile (C)]
          auto reduceDimAttr = d2m::ReduceDimAttr::get(ctx, reduceDim);
          Value scalerTile = scalerMemRef ? args[1] : Value();
          Value result = reduceTile(b, innerLoc, args[0], scalerTile,
                                    args.back(), reduceDimAttr, *reduceKind);
          linalg::YieldOp::create(b, innerLoc, result);
        });

    // Spread the reduced value back out, so that the elementwise ops consuming
    // this result see it in every lane rather than only in the row, column or
    // element the reduction collapsed onto. Reading through `accMap` and
    // writing through the identity replicates across the grid as well as within
    // each tile, so the result carries the source's full shape.
    Value outMemRef = allocTileBuffer(rewriter, loc, srcMemRefType.getShape(),
                                      tileType, memorySpace);
    linalg::GenericOp::create(
        rewriter, loc,
        /*resultTypes=*/TypeRange{},
        /*inputs=*/ValueRange{accMemRef},
        /*outputs=*/ValueRange{outMemRef}, ArrayRef<AffineMap>{accMap, srcMap},
        SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
        [&](OpBuilder &b, Location innerLoc, ValueRange args) {
          auto bcastTypeAttr =
              d2m::TileBcastTypeAttr::get(ctx, bcastTypeFor(reduceDim));
          Value result =
              d2m::TileBcastOp::create(b, innerLoc, args[1].getType(), args[0],
                                       bcastTypeAttr)
                  .getResult();
          linalg::YieldOp::create(b, innerLoc, result);
        });

    rewriter.replaceOp(op, outMemRef);
    return success();
  }
};

} // namespace

void populateReduceOpConversionPattern(TypeConverter &typeConverter,
                                       RewritePatternSet &patterns,
                                       PatternBenefit benefit) {
  patterns.add<ConvertReduceOp>(typeConverter, patterns.getContext());
}

} // namespace experimental
} // namespace npu
} // namespace triton
} // namespace mlir
