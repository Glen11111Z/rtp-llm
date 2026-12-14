#pragma once

#include <torch/extension.h>

#ifndef USE_PPU
#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_comm_kernels.h"
#endif

namespace torch_ext {

// NVLink push AllReduce / AllGather op registrations (see distributed/nvlink_comm.py).
inline void registerNvlinkCommBindings(py::module& rtp_ops_m) {
#ifndef USE_PPU
    rtp_ops_m.def("nvlink_allreduce_1shot_push",
                  &rtp_llm::nvlink_allreduce_1shot_push,
                  "1-shot triple-buffered Lamport push AllReduce",
                  py::arg("input"), py::arg("output"), py::arg("peer_ar_ptrs"), py::arg("ar_epoch_counter"),
                  py::arg("rank"), py::arg("world_size"), py::arg("slot_bytes"));
    rtp_ops_m.def("nvlink_allreduce_2shot_push",
                  &rtp_llm::nvlink_allreduce_2shot_push,
                  "2-shot triple-buffered Lamport push AllReduce",
                  py::arg("input"), py::arg("output"), py::arg("peer_ar_ptrs"), py::arg("ar_epoch_counter"),
                  py::arg("rank"), py::arg("world_size"), py::arg("slot_bytes"));
    rtp_ops_m.def("nvlink_push_allgather_bytes",
                  &rtp_llm::nvlink_push_allgather_bytes,
                  "Bit-exact multi-dtype double-buffered Push-AllGather",
                  py::arg("input"), py::arg("output"), py::arg("peer_ag_ptrs"), py::arg("peer_sem_ptrs"),
                  py::arg("ag_epoch_counter"), py::arg("dst_byte_offsets"), py::arg("rank"), py::arg("world_size"),
                  py::arg("ag_slot_bytes"));
    rtp_ops_m.def("nvlink_push_allgather_packed",
                  &rtp_llm::nvlink_push_allgather_packed,
                  "Fused multi-tensor pack + Push-AllGather + unpack",
                  py::arg("inputs"), py::arg("outputs"), py::arg("peer_ag_ptrs"), py::arg("peer_sem_ptrs"),
                  py::arg("ag_epoch_counter"), py::arg("rank"), py::arg("world_size"), py::arg("ag_slot_bytes"));
    rtp_ops_m.def("nvlink_allreduce_residual_rmsnorm",
                  &rtp_llm::nvlink_allreduce_residual_rmsnorm,
                  "Fused 1-shot Lamport push AllReduce + optional Residual + RMSNorm",
                  py::arg("input"), py::arg("residual"), py::arg("weight"), py::arg("norm_out"),
                  py::arg("residual_out"), py::arg("eps"), py::arg("weight_offset"), py::arg("peer_ar_ptrs"),
                  py::arg("ar_epoch_counter"), py::arg("rank"), py::arg("world_size"), py::arg("slot_bytes"));
#endif
}

}  // namespace torch_ext
