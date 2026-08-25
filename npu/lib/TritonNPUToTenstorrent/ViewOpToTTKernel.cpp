#include "PatternTritonNPUToTenstorrent.h"

#include "mlir/Transforms/DialectConversion.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "Utility.h"

namespace mlir {
namespace triton {
namespace npu {

namespace {

struct ConvertSplatOp : public OpConversionPattern<triton::SplatOp> {
  using OpConversionPattern<triton::SplatOp>::OpConversionPattern;
  using OpAdaptor = typename triton::SplatOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::SplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<IntegerType>(adaptor.getSrc().getType())) {
      rewriter.replaceOp(op, adaptor.getSrc());
      return success();
    }
    // A scalar reduce is replaced by the tile buffer holding its result, but
    // the op still declares an f32 result, so that buffer reaches us behind a
    // materialization cast. If what sits behind the cast is already the type
    // this view converts to, the view is a no-op on buffers and we forward it.
    // Erasing instead leaves the users to be patched up with materializations,
    // which for a value defined in the same block produces a self-referential
    // pair of unrealized casts that fails the dominance check.
    if (Value src = lookThroughMaterialization(
            adaptor.getSrc(),
            this->getTypeConverter()->convertType(op.getType()))) {
      rewriter.replaceOp(op, src);
      return success();
    }
    llvm::errs() << "splat src:  " << adaptor.getSrc() << "\n"
                 << "  src type: " << adaptor.getSrc().getType() << "\n"
                 << "  wanted:   "
                 << getTypeConverter()->convertType(op.getType()) << "\n";

    // otherwise just erase the view
    rewriter.replaceOp(op, adaptor.getSrc());
    return success();
  }
};

template <typename OpTy>
struct ViewOpEraser : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpTy::Adaptor;

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<IntegerType>(adaptor.getSrc().getType())) {
      rewriter.replaceOp(op, adaptor.getSrc());
      return success();
    }
    // A scalar reduce is replaced by the tile buffer holding its result, but
    // the op still declares an f32 result, so that buffer reaches us behind a
    // materialization cast. If what sits behind the cast is already the type
    // this view converts to, the view is a no-op on buffers and we forward it.
    // Erasing instead leaves the users to be patched up with materializations,
    // which for a value defined in the same block produces a self-referential
    // pair of unrealized casts that fails the dominance check.
    if (Value src = lookThroughMaterialization(
            adaptor.getSrc(),
            this->getTypeConverter()->convertType(op.getType()))) {
      rewriter.replaceOp(op, src);
      return success();
    }
    // otherwise just erase the view
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateViewOpConversionPattern(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     PatternBenefit benefit) {
  patterns.add<ConvertSplatOp>(typeConverter, patterns.getContext());

  patterns.add<ViewOpEraser<triton::ExpandDimsOp>>(typeConverter,
                                                   patterns.getContext());
  patterns.add<ViewOpEraser<triton::BroadcastOp>>(typeConverter,
                                                  patterns.getContext());
}

} // namespace npu
} // namespace triton
} // namespace mlir
