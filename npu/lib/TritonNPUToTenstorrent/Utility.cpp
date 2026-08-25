#include "Utility.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Conversion/MLIRTypes.h"

#include "npu/include/Dialect/TritonTenstorrent/IR/Dialect.h"
#include "npu/include/Dialect/TritonTenstorrent/Transforms/Utility.h"

// Tenstorrent TTKernel includes
#include "ttmlir/Dialect/TTKernel/IR/TTKernel.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOps.h"

using namespace mlir;

namespace mlir::triton::npu {

Value getPtrByteOffset(Value convertedPtr) {
  // Walk, rather than peel a single layer: the conversion framework readily
  // produces chains (memref -> !tt.ptr -> i32) when several patterns each
  // bridge part of the gap between the offset and the buffer type.
  while (convertedPtr) {
    if (isa<IntegerType>(convertedPtr.getType()))
      return convertedPtr;

    auto castOp = convertedPtr.getDefiningOp<UnrealizedConversionCastOp>();
    if (!castOp || castOp.getInputs().size() != 1)
      return Value();
    convertedPtr = castOp.getInputs()[0];
  }
  return Value();
}

Value lookThroughMaterialization(Value v, Type wanted) {
  while (v) {
    if (v.getType() == wanted)
      return v;

    auto castOp = v.getDefiningOp<UnrealizedConversionCastOp>();
    if (!castOp || castOp.getInputs().size() != 1)
      return Value();
    v = castOp.getInputs()[0];
  }
  return Value();
}

} // namespace mlir::triton::npu

namespace mlir::arith {

Value createConstantI1(Location loc, OpBuilder &rewriter, bool v) {
  auto i1Ty = rewriter.getIntegerType(1);
  return ConstantOp::create(rewriter, loc, i1Ty, IntegerAttr::get(i1Ty, v));
}

Value createConstantI32(Location loc, OpBuilder &rewriter, int32_t v) {
  auto i32Ty = rewriter.getIntegerType(32);
  return ConstantOp::create(rewriter, loc, i32Ty, IntegerAttr::get(i32Ty, v));
}

Value createConstantI64(Location loc, OpBuilder &rewriter, int64_t v) {
  auto i64Ty = rewriter.getIntegerType(64);
  return ConstantOp::create(rewriter, loc, i64Ty, IntegerAttr::get(i64Ty, v));
}

Value createConstantF16(Location loc, OpBuilder &rewriter, float v) {
  auto f16Ty = triton::type::f16Ty(rewriter.getContext());
  return ConstantOp::create(rewriter, loc, f16Ty, rewriter.getF16FloatAttr(v));
}

Value createConstantF32(Location loc, OpBuilder &rewriter, float v) {
  auto f32Ty = triton::type::f32Ty(rewriter.getContext());
  return ConstantOp::create(rewriter, loc, f32Ty, rewriter.getF32FloatAttr(v));
}

Value createConstantF64(Location loc, OpBuilder &rewriter, double v) {
  auto f64Ty = triton::type::f64Ty(rewriter.getContext());
  return ConstantOp::create(rewriter, loc, f64Ty, rewriter.getF64FloatAttr(v));
}

Value createIndexConstant(Location loc, OpBuilder &builder, int64_t value) {
  auto indexTy = builder.getIndexType();
  return ConstantOp::create(builder, loc, indexTy,
                            IntegerAttr::get(indexTy, value));
}

} // namespace mlir::arith
