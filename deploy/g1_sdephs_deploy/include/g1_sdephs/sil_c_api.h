#ifndef G1_SDEPHS_SIL_C_API_H_
#define G1_SDEPHS_SIL_C_API_H_

#ifdef _WIN32
#define G1_SDEPHS_API __declspec(dllexport)
#else
#define G1_SDEPHS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct G1SdephsHandle G1SdephsHandle;

// Status functions return 0 on success and -1 on failure. The error string
// belongs to the calling thread and is valid until its next API operation.
G1_SDEPHS_API const char* g1_sdephs_last_error(void);

// Select virtual PD (0) or measured torque (1). Returns NULL on failure.
// Serialize calls on each handle and release it with g1_sdephs_destroy.
G1_SDEPHS_API G1SdephsHandle* g1_sdephs_create(const char* weights_path,
                                               float max_vx, int effort_source);
G1_SDEPHS_API void g1_sdephs_destroy(G1SdephsHandle* handle);
G1_SDEPHS_API int g1_sdephs_reset(G1SdephsHandle* handle, int immediate_policy);
G1_SDEPHS_API int g1_sdephs_set_virtual_tau(G1SdephsHandle* handle,
                                            const float* tau_29);
G1_SDEPHS_API int g1_sdephs_start_move_to_default(G1SdephsHandle* handle,
                                                  double now_s,
                                                  const float* q_29);
G1_SDEPHS_API int g1_sdephs_start_policy(G1SdephsHandle* handle, double now_s);
G1_SDEPHS_API int g1_sdephs_trigger_estop(G1SdephsHandle* handle);
G1_SDEPHS_API int g1_sdephs_recover_damping(G1SdephsHandle* handle);

// The optional CSV stays open across resets. Both outputs use the latest
// completed pre_step/post_step pair. control_hz is the simulated PD rate.
G1_SDEPHS_API int g1_sdephs_log_open(G1SdephsHandle* handle, const char* path);
G1_SDEPHS_API int g1_sdephs_log_write(G1SdephsHandle* handle);
G1_SDEPHS_API int g1_sdephs_log_close(G1SdephsHandle* handle);
G1_SDEPHS_API int g1_sdephs_print_status_card(G1SdephsHandle* handle,
                                              double control_hz);

// Buffer suffixes specify required element counts. Only the joint feedback
// in pre_step uses DDS order. All other joint buffers use policy order.
G1_SDEPHS_API int g1_sdephs_pre_step(G1SdephsHandle* handle, const float* q_29,
                                     const float* dq_29,
                                     const float* tau_est_29,
                                     const float* quat_wxyz_4,
                                     const float* gyro_3, const float* cmd_3,
                                     float dt, int advance_planner,
                                     float* out_obs_129, float* out_ref_4);

// out_state receives the integer value of g1_sdephs::OutputState.
G1_SDEPHS_API int g1_sdephs_post_step(G1SdephsHandle* handle,
                                      const float* raw_action_29,
                                      int update_last_action, double now_s,
                                      const float* q_29, const float* dq_29,
                                      float* out_q_des_29, float* out_kp_29,
                                      float* out_kd_29, int* out_state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // G1_SDEPHS_SIL_C_API_H_
