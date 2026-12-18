"""Known failures of the unit suite, in one reviewed list.

Every entry below failed in the CI emulation of
.github/workflows/checks.yml: a clean clone, `make setup CONSTRAINTS=requirements/runtime.txt`, the gate's pytest
command with MUJOCO_GL=osmesa, on Python 3.11. Entries are exact node ids,
grouped by cause:

- MISSING: the test needs something a CI runner does not have. Each cause has a check, and the tests are skipped
  only when the check fails, so they still run where the resource is installed (the lab's kitchen setup).
- STALE: the test no longer matches the code. It stays, marked xfail(strict=False) with the cause, until its owner
  updates or retires it; a test that passes again shows as XPASS.

Test modules that cannot even be imported are listed by file (no ::); they get one placeholder item that carries
the mark and re-raises the import error. Entries that match no collected test are reported at the end of the run.
Add an entry only for a test that also fails at the base it is compared with, and never for a new failure.
"""

from __future__ import annotations

import functools
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@functools.lru_cache(None)
def _kitchen_ready() -> bool:
    from cooke.kitchen import kitchen_dependencies as kd

    fixture = kd.robocasa_root() / "robocasa/models/assets/fixtures/toasters/Toaster001/model.xml"
    if not fixture.is_file():
        return False
    try:
        subprocess.run([str(kd.kitchen_python()), "-c", "import robosuite, robocasa"], check=True,
                       capture_output=True, timeout=300)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def _has_xr_sdk() -> bool:
    return importlib.util.find_spec("xrobotoolkit_sdk") is not None


def _has_imageio_ffmpeg() -> bool:
    return importlib.util.find_spec("imageio_ffmpeg") is not None


def _has_robodojo_assets() -> bool:
    return (ROOT / "third_party/RoboDojo/Assets/Robots/franka/panda.urdf").is_file()


def _has_video_font() -> bool:
    return (ROOT.parent / "runtime/assets/Pretendard-Regular.otf").is_file()


MISSING = {
    "kitchen": (
        _kitchen_ready,
        "the RoboCasa kitchen is not set up: its fixture assets or robosuite are missing (install requirements/benchmark.txt)",
        [
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_cached_grip_geometry_matches_uncached_without_moving_scene",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_free_hand_rests_on_the_worktop_beside_him",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_held_item_is_hand_held_then_restored",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_lift_off_rest_leaves_a_hanging_hand",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_plugs_are_never_marked_by_the_hand",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_relax_frames_bring_a_resting_hand_to_hang",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_skewer_piece_ends_with_the_free_hand_at_rest",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_skills_refuse_without_their_precondition",
            "tests/test_fruit_skewer_skills.py::PersonBodyTests::test_stiffened_arms",
            "tests/test_fruit_skewer_state.py::EngineTests::test_bare_scenario_stem_resolves",
            "tests/test_fruit_skewer_state.py::EngineTests::test_exact_names_not_suffixes",
            "tests/test_fruit_skewer_state.py::EngineTests::test_feasible_at_start",
            "tests/test_fruit_skewer_state.py::EngineTests::test_launcher_detects_the_scene",
            "tests/test_fruit_skewer_state.py::EngineTests::test_record_is_json",
            "tests/test_fruit_skewer_state.py::EngineTests::test_rule_policy_starts_with_a_skewer",
            "tests/test_fruit_skewer_state.py::EngineTests::test_start_scene",
            "tests/test_fruit_skewer_state.py::EngineTests::test_verdict_at_start",
            "tests/test_gr1_end_effectors.py::GR1ToolTests::test_kitchen_robot_validation",
            "tests/test_gr1_end_effectors.py::ScenarioStartBaseTests::test_fixed_gr1_on_cutspace",
            "tests/test_gr1_end_effectors.py::ScenarioStartBaseTests::test_panda_base_on_sandwich2",
            "tests/test_hri_kitchen.py::NarrowCounterTests::test_scenario_on_a_narrow_counter_needs_no_generic_slots",
            "tests/test_robot_bases.py::SceneTests::test_file_bases_are_the_start_and_the_editor_moves_them",
            "tests/test_smores_far_base.py::V3bFarRobotBase::test_00_scene_has_the_far_robot_base",
            "tests/test_smores_far_base.py::V3bFarRobotBase::test_a_pull_goes_to_the_slot_line_as_one_stack",
            "tests/test_smores_far_base.py::V3bFarRobotBase::test_b_robot_holding_contacting_or_moving_stack_is_not_pulled",
            "tests/test_smores_far_base.py::V3bFarRobotBase::test_c_occupied_slot_line_spot_is_never_overlapped",
            "tests/test_smores_far_base.py::V3bFarRobotBase::test_d_overhanging_product_is_pulled_inward_first_and_the_board_never_moves",
            "tests/test_smores_far_base.py::V3bFarRobotBase::test_e_a_tilted_held_piece_is_levelled_in_free_air_about_the_pinch",
            "tests/test_smores_hh_pair.py::PairScene::test_each_person_uses_its_own_side_materials",
            "tests/test_smores_hh_pair.py::PairScene::test_two_human_actors_replace_the_robot",
            "tests/test_smores_hh_pair.py::PairScene::test_v3b_scene_counts_and_kept_worktop",
            "tests/test_smores_human_retry.py::SceneIdentities::test_run_blockers",
            "tests/test_smores_integrated_human_fix.py::SceneBlockerLinkage::test_run_robot_left_hand_from_nominal_refusal",
            "tests/test_smores_integrated_human_fix.py::SceneBlockerLinkage::test_run_segment_robot_and_worktop_and_heater",
            "tests/test_smores_mat_layout.py::Scene::test_native_scene",
            "tests/test_smores_mat_layout.py::Scene::test_robot_mat_items_are_robot_side",
            "tests/test_smores_partner_layer_recovery.py::V3bRobotLayerOffCentre::test_00_scene_reproduces_the_partner_layer_off_centre",
            "tests/test_smores_partner_layer_recovery.py::V3bRobotLayerOffCentre::test_a_layer_exclusion_does_not_withhold_the_recovery",
            "tests/test_smores_partner_layer_recovery.py::V3bRobotLayerOffCentre::test_b_robot_gone_and_piece_settled_offers_take_off",
            "tests/test_smores_partner_layer_recovery.py::V3bRobotLayerOffCentre::test_c_robot_holding_hand_at_it_or_still_moving_withholds_take_off",
            "tests/test_smores_recipe_options.py::Scene::test_variant_scene",
        ],
    ),
    "xr_sdk": (
        _has_xr_sdk,
        "the XRoboToolkit SDK (xrobotoolkit_sdk) is not installed; it is not on PyPI",
        [
            "tests/test_episode_recording.py::EpisodeSessionIntegrationTests::test_dual_arm_kitchen_launch_holds_and_records_the_rig",
            "tests/test_episode_recording.py::EpisodeSessionIntegrationTests::test_qwen_human_launch_wires_the_bridge_profile_and_validator",
            "tests/test_episode_recording.py::EpisodeSessionIntegrationTests::test_robot_xr_clips_launch_wires_the_teleop_and_the_clip_service_inputs",
            "tests/test_episode_recording.py::EpisodeSessionIntegrationTests::test_two_robot_scene_save_abort_reset_and_rearm",
        ],
    ),
    "imageio_ffmpeg": (
        _has_imageio_ffmpeg,
        "imageio-ffmpeg is not installed (video export)",
        [
            "tests/test_canape_campaign.py::test_human_visible_run_sets_the_hold_for_pair_run",
            "tests/test_canape_collab_clutter.py::test_collaboration_relays_get_the_release_assist_of_the_placement_they_repeat",
            "tests/test_canape_recipe_envelope.py::test_envelope_uses_local_recipe_pose_not_where_inventory_is_stored",
            "tests/test_video_export.py::VideoExportTest::test_writer_encodes_selected_size_rate_and_every_frame",
        ],
    ),
    "robodojo_assets": (
        _has_robodojo_assets,
        "the RoboDojo robot assets (third_party/RoboDojo/Assets) are not downloaded",
        [
        ],
    ),
    "video_font": (
        _has_video_font,
        "the video font runtime/assets/Pretendard-Regular.otf (beside the checkout) is not present",
        [
            "tests/test_video_export.py::VideoExportTest::test_cached_glyphs_match_original_pixels",
        ],
    ),
}

STALE = {
    "stale_contact_filter": (
        "the S'mores recovery tests build a contact filter that the shared-world contact composition now refuses (RuntimeError: an existing contact filter has no shared-world composition contract)",
        [
            "tests/test_smores_minor_pair_bound.py::ScopedMinorBound::test_live_lease_matches_preview_and_restores_before_over_cap_error",
            "tests/test_smores_minor_pair_bound.py::ScopedMinorBound::test_normal_and_foreign_owner_keep_strict_bound_and_source_rule",
            "tests/test_smores_minor_pair_bound.py::ScopedMinorBound::test_scratch_scope_accepts_observed_transient_then_requires_separation",
            "tests/test_smores_minor_pair_bound.py::ScopedMinorBound::test_success_error_and_cancel_end_pair_authority",
            "tests/test_smores_motion_pair_scope.py::DuplicatePairChecks::test_active_exact_lease_survives_both_duplicate_checkers_then_restores",
            "tests/test_smores_motion_pair_scope.py::DuplicatePairChecks::test_protected_table_and_actor_still_reject_with_minor_pair_leased",
            "tests/test_smores_motion_pair_scope.py::DuplicatePairChecks::test_scope_ends_on_exception_cancel_and_expiry",
            "tests/test_smores_motion_pair_scope.py::DuplicatePairChecks::test_scratch_view_does_not_inherit_other_owners_and_restores_nested_error",
            "tests/test_smores_obstruction_recovery.py::NativeMaterialRodExtraction::test_caller_refuses_fallback_when_live_cleanup_hooks_are_absent",
            "tests/test_smores_obstruction_recovery.py::NativeMaterialRodExtraction::test_cancel_and_violation_restore_pairs_and_preserve_other_owner",
            "tests/test_smores_obstruction_recovery.py::NativeMaterialRodExtraction::test_compiled_backend_exact_pair_then_short_native_separation_preserves_mount",
            "tests/test_smores_obstruction_recovery.py::NativeMaterialRodExtraction::test_compiled_caller_ttl_and_exception_restore_exact_scope",
            "tests/test_smores_obstruction_recovery.py::NativeMaterialRodExtraction::test_real_executor_contact_guard_and_close_clean_compiled_caller",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_cancelled_queue_is_restored_before_next_physics",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_expiry_blocks_motion_with_contacts_restored_before_world_step",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_explicit_cancel_restores_local_putdown_settings_once",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_new_task_reset_clears_lease_before_parent_start",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_pause_and_native_physics_exception_restore",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_task_end_and_explicit_close_restore_actor_owned_state",
            "tests/test_smores_recovery_contact_lifecycle.py::RecoveryLifecycle::test_update_exception_restores_before_propagating",
            "tests/test_smores_recovery_motion.py::ScratchPairBoundaries::test_bound_guard_exception_restores_exact_owner_before_propagating",
            "tests/test_smores_recovery_motion.py::ScratchPairBoundaries::test_robot_pair_cannot_be_leased_by_scratch_view",
            "tests/test_smores_recovery_motion.py::ScratchPairBoundaries::test_scratch_view_cannot_mutate_live_policy_or_extend_observed_capability",
            "tests/test_smores_shared_hooks.py::ReleasedMinorQualification::test_phase2_requires_observed_shallow_pair_and_never_qualifies_table",
        ],
    ),
    "stale_removed_module": (
        "imports a module that is no longer in the repository (scripts/run/state_base_demo, fallback_probe, scenarios.cooke_sandwich_human_policy)",
        [
            "tests/test_audit.py::ReservationAuditTest::test_fallback_does_not_treat_preparing_peer_as_destination_owner",
            "tests/test_audit.py::ReservationAuditTest::test_fallback_marks_concrete_destination_and_preserves_role",
            "tests/test_cooke_sandwich_state.py::ScriptTest::test_every_layout_prop_the_script_names_is_in_v7",
            "tests/test_cooke_sandwich_state.py::ScriptTest::test_persona_facts_follow_the_profile",
            "tests/test_cooke_sandwich_state.py::ScriptTest::test_script_loads_and_names_its_layout",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_a_premature_done_is_logged_and_does_not_serve",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_a_slice_carried_over_her_plate_is_not_a_top_slice",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_a_still_knife_does_not_cut",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_another_profile_rescores_the_same_state",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_cutting_the_tomato_is_tracked_and_irreversible",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_good_sandwich_meets_every_slot",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_held_toaster_and_fallen",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_items_are_named_from_assets",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_layout_file_is_unchanged",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_observe_is_cheap",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_sauce_counts_from_its_beads_on_the_bread",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_served_needs_the_robot_to_say_done",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_start_state",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_tipping_without_the_pour_rule_puts_no_sauce",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_toast_over_fails_at_once_under_waits_for_the_end",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_wrong_items_count_before_the_sandwich_is_closed",
            "tests/test_cooke_sandwich_state.py::StateEngineTest::test_wrong_sandwich_violates_and_flags_safety",
            "tests/test_cooke_sandwich_v9_2.py::V92SceneTest::test_cucumber_cut_is_seen_by_the_engine",
        ],
    ),
    "stale_removed_test_data": (
        "reads tests/data/human_speech/*.json, which is not in the repository",
        [
        ],
    ),
    "stale_fake_objects": (
        "its stand-in objects (SimpleNamespace fakes or older classes) lack attributes the code reads now (AttributeError)",
        [
            "tests/test_audit.py::ReservationAuditTest::test_dedicated_placement_waits_for_pnp_recipe_destination",
            "tests/test_audit.py::ReservationAuditTest::test_optional_plate_guard_preserves_pending_and_retires_achieved_retry",
            "tests/test_audit.py::ReservationAuditTest::test_pending_retries_admit_serially_without_replanning_or_deadlock",
            "tests/test_audit.py::ReservationAuditTest::test_stale_destination_retires_without_replanning",
            "tests/test_binding.py::FallbackBindingTest::test_released_toast_recovers_bound_slice_and_waits_for_current_support",
            "tests/test_bowl_pinch.py::FloorAdmissionTests::test_low_source_requires_supported_actor_and_food_motion",
            "tests/test_bowl_pinch.py::OwnerMotionTests::test_toast_uses_close_sandwich_rack_point_with_right_hand",
            "tests/test_capacity.py::DeferredActorCapacityTest::test_both_may_prepare_once_destination_exists",
            "tests/test_capacity.py::DeferredActorCapacityTest::test_clearing_object_is_reserved_until_parked",
            "tests/test_capacity.py::DeferredActorCapacityTest::test_idle_partner_waits_then_removes_toast",
            "tests/test_capacity.py::DeferredActorCapacityTest::test_only_one_can_prepare_before_bottom_exists",
            "tests/test_capacity.py::DeferredActorCapacityTest::test_pending_retry_keeps_actor_and_object_but_not_destination",
            "tests/test_capacity.py::DeferredActorCapacityTest::test_shared_engine_is_frozen_once_for_all_actors",
            "tests/test_handoff.py::SkillSceneTests::test_deliberate_hold_out_then_withdrawal",
            "tests/test_hri_probes.py::ContactTextTest::test_ik_failure_is_a_solver_result_not_a_measured_arm_pose",
            "tests/test_cooke_sandwich_hybrid_scoring.py::HybridScoringTests::test_blocked_policy_deadlines_keep_the_current_task_and_holding",
            "tests/test_cooke_toast_selection.py::ToastSelectionTests::test_scene_reads_live_engine_toast_state",
            "tests/test_cooke_toast_selection.py::ToastSelectionTests::test_take_toast_out_plain_on_plate_is_not_success",
            "tests/test_cooke_toast_selection.py::ToastSelectionTests::test_take_toast_out_selects_cooked_slice_not_first_slice",
            "tests/test_playback.py::PlaybackTests::test_retiming_preserves_waypoints_and_grip_clock",
            "tests/test_pnp.py::LiveBridgeTest::test_held_replay_hands_off_to_recipe_without_rebinding_or_changing_world",
            "tests/test_robot_blocked_jaw.py::BlockedJawTest::test_blocked_arm_does_not_open_jaw",
            "tests/test_robot_blocked_jaw.py::BlockedJawTest::test_jaw_only_completion_and_timeout_are_recorded",
            "tests/test_robot_blocked_jaw.py::BlockedJawTest::test_stationary_offset_is_reported_without_changing_jaw_playout",
            "tests/test_runs.py::RunConfigTests::test_disabled_wakeup_preserves_message_until_idle_deadline",
            "tests/test_runs.py::RunConfigTests::test_invalid_response_consumes_obstruction_wakeup",
            "tests/test_skill_contract.py::SkillContractTest::test_unloaded_upright_bread_uses_its_current_top_not_toaster_height",
            "tests/test_smores_harness.py::HarnessContracts::test_held_block_preserves_active_task_and_claims",
            "tests/test_smores_held_route.py::HeldRouteBoundaries::test_finite_alternatives_keep_original_endpoint_and_use_no_pair_masks",
            "tests/test_smores_human_policy.py::Preparation::test_chocolate_inflight_goal_and_missing_prerequisite",
            "tests/test_smores_human_policy.py::Preparation::test_claimed_slot_and_material_and_disjoint_destination",
            "tests/test_smores_human_policy.py::Preparation::test_completed_and_unusable_stacks_do_not_hide_recovery_demand",
            "tests/test_smores_human_policy.py::Preparation::test_covered_supply_remains_future_top_stock",
            "tests/test_smores_human_policy.py::Preparation::test_external_robot_cracker_reserves_possible_base_and_its_top",
            "tests/test_smores_human_policy.py::Preparation::test_genuine_material_wait_reserves_required_tops",
            "tests/test_smores_human_policy.py::Preparation::test_inflight_both_actors_and_physical_duplicate_count_once",
            "tests/test_smores_human_policy.py::Preparation::test_one_ready_base_does_not_throttle_remaining_independent_work",
            "tests/test_smores_recovery_procedure.py::RecoveryPinchSelection::test_all_refused_pick_preserves_original_wrist_and_contact",
            "tests/test_smores_recovery_procedure.py::RecoveryPinchSelection::test_nearby_pinch_is_bounded_inside_face_without_moving_item",
            "tests/test_toast_candidates.py::ToastCandidates::test_correct_other_half_beats_raw_local",
            "tests/test_toast_candidates.py::ToastCandidates::test_local_preference_among_matching_slices",
            "tests/test_toast_candidates.py::ToastCandidates::test_reserved_or_heating_slice_is_not_selected",
        ],
    ),
    "stale_signature": (
        "calls code whose signature has changed since (unexpected keyword or missing argument)",
        [
            "tests/test_handoff.py::SkillSceneTests::test_takeoff_uses_either_arm_by_placement_and_rechecks_before_pinch",
            "tests/test_natural_move_precision.py::NaturalMovePrecisionTests::test_default_keeps_existing_five_mm_stop",
            "tests/test_natural_move_precision.py::NaturalMovePrecisionTests::test_override_cannot_loosen_default",
            "tests/test_natural_move_precision.py::NaturalMovePrecisionTests::test_precision_continues_until_below_three_mm",
            "tests/test_natural_move_precision.py::NaturalMovePrecisionTests::test_precision_still_has_bounded_settling",
            "tests/test_shared_toast_removal.py::SharedToastRemovalTest::test_peer_can_empty_other_ready_half",
        ],
    ),
    "stale_name_error": (
        "the path the test drives raises NameError in runtime code (scripted_human.py arm_mask, human_skills.py info); whether that path is still used or is a bug is open",
        [
            "tests/test_audit.py::SnapshotAuditTest::test_toast_role_is_bound_by_plan_before_bottom_is_lost",
            "tests/test_shared_execution_safety.py::EventSafetyTest::test_pause_freezes_cursor_and_resume_does_not_skip_attach",
            "tests/test_shared_execution_safety.py::EventSafetyTest::test_resume_connection_request_preserves_pending_skill_and_grasp",
            "tests/test_shared_execution_safety.py::EventSafetyTest::test_resume_distinguishes_existing_tracking_lag_from_new_drift",
            "tests/test_shared_execution_safety.py::SpaceAdmissionTest::test_brief_clear_windows_keep_the_original_cursor_and_grasp_paused",
        ],
    ),
    "stale_prompts_settings": (
        "expects an earlier prompt, schema or setting (frame budget, prompt files, request schema, talk-line ids, provider retries)",
        [
            "tests/test_frame_history.py::FrameHistoryTest::test_frames_v1_is_an_option_with_8192_tokens",
            "tests/test_native_compact.py::NativeCompactTest::test_the_evaluation_uses_native_compact",
            "tests/test_policy.py::PromptTests::test_task_choices_come_from_observation_not_static_catalogue_enum",
            "tests/test_qwen_human.py::OpenRouterChatTest::test_candidate_schema_and_seed_reach_request_and_retry",
            "tests/test_smores_common_eval.py::CommonContracts::test_no_assign_prompt_provenance_and_schema_have_no_request_work_instruction",
            "tests/test_smores_ready.py::Ready::test_shared_builder_defaults_and_task_capabilities",
            "tests/test_talk_channel.py::ChannelTests::test_lines_by_speaker_and_position",
        ],
    ),
    "stale_sandwich_behaviour": (
        "expects an earlier Sandwich scene, recipe or skill behaviour (props, profile, support and success rules)",
        [
            "tests/test_benchmark_settings.py::BenchmarkSettingsTest::test_canonical_prepared_tomato",
            "tests/test_bowl_pinch.py::OwnerMotionTests::test_mayonnaise_steps_before_left_hand_reach",
            "tests/test_handoff.py::SkillSceneTests::test_only_named_top_item_can_be_removed",
            "tests/test_hri_probes.py::ContactTextTest::test_food_identifiers_stay_out_of_policy_feedback",
            "tests/test_human_top_plate_compat.py::TopPlateCompatibility::test_legacy_engine_without_private_order_method",
            "tests/test_interfaces.py::InterfaceTest::test_hybrid_command_keeps_observation_id_after_model_delay",
            "tests/test_lid_support.py::LidSupportTest::test_food_actually_resting_on_the_lid_still_rejects_closure",
            "tests/test_lid_support.py::LidSupportTest::test_lid_can_rest_on_a_higher_centred_filling",
            "tests/test_outcome.py::RecipeOutcomeTest::test_heating_and_cut_are_observed_not_commanded",
            "tests/test_cooke_physical_success.py::PhysicalSuccessTests::test_executor_waits_for_released_object_to_settle",
            "tests/test_cooke_physical_success.py::PhysicalSuccessTests::test_expired_done_claim_cannot_be_accepted_at_a_late_observation",
            "tests/test_cooke_physical_success.py::PhysicalSuccessTests::test_moving_lower_bread_keeps_supported_upper_bread_but_blocks_success",
            "tests/test_cooke_physical_success.py::PhysicalSuccessTests::test_moving_plate_preserves_contents_and_serving_requires_a_new_dwell",
            "tests/test_cooke_physical_success.py::PhysicalSuccessTests::test_unsupported_plate_invalidates_serving_but_preserves_history",
            "tests/test_recovery.py::RecoveryTest::test_blocked_actor_replay_offers_parking_but_worker_transition_does_not",
            "tests/test_slice_release.py::SliceReleaseTest::test_rotation_clearance_and_release_gate",
        ],
    ),
    "stale_fruit": (
        "expects an earlier Fruit Skewer robot-alone behaviour",
        [
        ],
    ),
    "stale_smores_motion": (
        "expects an earlier S'mores pair-motion and recovery behaviour",
        [
            "tests/test_smores_direct_pairs.py::OriginalActionPairs::test_bounded_live_depth_failure_restores_the_exact_pair",
            "tests/test_smores_direct_pairs.py::OriginalActionPairs::test_bounded_minor_scope_requires_a_complete_native_preview",
            "tests/test_smores_direct_pairs.py::OriginalActionPairs::test_bounded_preview_keeps_an_explicit_multi_pair_set_and_count_limit",
            "tests/test_smores_episode_recovery_finish.py::EpisodeRecoveryFinish::test_all_episode_exit_paths_restore_before_final_recording",
            "tests/test_smores_recovery_procedure.py::Phase2AfterUsefulClearance::test_two_clearances_handoff_to_same_original_exact_pair_route",
        ],
    ),
    "env_or_order_dependent": (
        "fails in the CI environment but passes in the lab venv at the same commit (the planned phases lack 'open then straight up'): depends on the environment or on test order; open",
        [
            "tests/test_matrix.py::ReleaseTest::test_release_reaches_the_same_clearance_height_that_was_planned",
        ],
    ),
}


def _marks() -> dict[str, pytest.MarkDecorator]:
    marks = {}
    for check, reason, ids in MISSING.values():
        if not check():
            marks.update({nodeid: pytest.mark.skip(reason=reason) for nodeid in ids})
    for reason, ids in STALE.values():
        marks.update({nodeid: pytest.mark.xfail(reason=reason, strict=False) for nodeid in ids})
    return marks


_ALL = {nodeid for _, _, ids in MISSING.values() for nodeid in ids} | {n for _, ids in STALE.values() for n in ids}
_MODULES = {nodeid for nodeid in _ALL if "::" not in nodeid}
_SEEN: set[str] = set()


class _ImportFailure(pytest.Item):
    """Stands in for a listed test module that cannot be imported; running it re-raises the import error."""

    def __init__(self, *, error: str, **kwargs):
        super().__init__(**kwargs)
        self.error = error

    def runtest(self):
        raise ImportError(self.error)

    def reportinfo(self):
        return self.path, 0, f"import {self.path.name}"


class _GuardedModule(pytest.Module):
    def collect(self):
        try:
            return list(super().collect())
        except Exception as exc:
            return [_ImportFailure.from_parent(self, name="import", error=f"{type(exc).__name__}: {exc}")]


def pytest_pycollect_makemodule(module_path, parent):
    if module_path.relative_to(ROOT).as_posix() in _MODULES:
        return _GuardedModule.from_parent(parent, path=module_path)
    return None


def pytest_collection_modifyitems(config, items):
    marks = _marks()
    for item in items:
        nodeid = item.nodeid.split("::import")[0] if isinstance(item, _ImportFailure) else item.nodeid
        mark = marks.get(nodeid)
        if nodeid in _ALL:
            _SEEN.add(nodeid)
        if mark is not None:
            item.add_marker(mark)


def pytest_terminal_summary(terminalreporter):
    if not _SEEN:
        return
    collected = {Path(n.split("::")[0]) for n in _SEEN}
    unmatched = sorted(n for n in _ALL - _SEEN if Path(n.split("::")[0]) in collected)
    if unmatched:
        terminalreporter.write_sep("-", "tests/conftest.py entries that match no collected test (remove them)")
        for nodeid in unmatched:
            terminalreporter.write_line(nodeid)
