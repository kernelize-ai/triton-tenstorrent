#ifndef TRITON_NPU_CONVERSION_TRITONNPU_TO_TENSTORRENT_UTILITY_H
#define TRITON_NPU_CONVERSION_TRITONNPU_TO_TENSTORRENT_UTILITY_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"

namespace mlir {

namespace triton {
namespace npu {
static constexpr llvm::StringLiteral kTTNumCommonArgsAttr =
    "tt.num_common_args";
static constexpr llvm::StringLiteral kTTNumPerCoreArgsAttr =
    "tt.num_per_core_args";
static constexpr llvm::StringLiteral kAccessorBaseArgIndexAttr =
    "tt.accessor_base_arg_index";

namespace PerCoreArgOffsets {
constexpr int kBlockStart = 0;
constexpr int kBlockEnd = 1;
constexpr int kNumBlocks = 2;
constexpr int kThreadId = 3;
} // namespace PerCoreArgOffsets

// A converted tt.ptr carries a byte offset relative to its base buffer; the
// base itself is recovered structurally at the load/store. The type converter
// still gives such a value a buffer type, so the offset reaches a pattern
// wrapped in the materialization casts the conversion framework inserts to
// bridge the two. This unwraps them and returns the integer offset, or a null
// Value if the chain holds no offset at all (i.e. it is a bare base pointer).
Value getPtrByteOffset(Value convertedPtr);

// Values that cross between the control and data planes reach a pattern behind
// the materialization casts the conversion framework inserts to bridge the two
// representations, and the outermost type is whichever one the framework needed
// last -- not necessarily the one carrying the payload. Walks such a chain for
// a value of type `wanted`, returning null if the chain holds none.
Value lookThroughMaterialization(Value v, Type wanted);

} // namespace npu
} // namespace triton

namespace arith {

Value createConstantI1(Location loc, OpBuilder &rewriter, bool v);
Value createConstantI32(Location loc, OpBuilder &rewriter, int32_t v);
Value createConstantI64(Location loc, OpBuilder &rewriter, int64_t v);
Value createConstantF16(Location loc, OpBuilder &rewriter, float v);
Value createConstantF32(Location loc, OpBuilder &rewriter, float v);
Value createConstantF64(Location loc, OpBuilder &rewriter, double v);

Value createIndexConstant(Location loc, OpBuilder &builder, int64_t value);

} // namespace arith
} // namespace mlir

#endif // TRITON_NPU_CONVERSION_TRITONNPU_TO_TENSTORRENT_UTILITY_H
