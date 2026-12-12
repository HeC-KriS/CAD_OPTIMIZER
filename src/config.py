"""Configuration definitions for LLM and agent execution."""

import json
import os
from typing import Any, Dict, List, Optional, Union
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file in the workspace
load_dotenv()


def get_required_env_model() -> str:
    """Retrieves the Ollama model name strictly from the environment/.env.
    Defaults to 'qwen2.5-coder:7b' if not set.
    """
    model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
    return model.strip()


def is_thinking_model_name(model_name: str) -> bool:
    """Auto-detects if the configured model is a reasoning/thinking model (e.g. R1)."""
    name = model_name.lower()
    return any(k in name for k in ("r1", "reason", "thinking", "deepseek-r"))


class LLMConfig(BaseModel):
    """Configuration for local Ollama LLM."""

    model: str = Field(
        default_factory=get_required_env_model,
        description="Ollama model tag loaded dynamically from OLLAMA_MODEL in .env",
    )
    base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        description="Local Ollama server API base URL",
    )
    temperature: float = Field(
        default_factory=lambda: float(os.getenv("OLLAMA_TEMPERATURE", "0.0")),
        ge=0.0,
        le=2.0,
        description="Sampling temperature for deterministic tool execution",
    )
    num_ctx: int = Field(
        default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "4096")),
        description="Ollama context window size (optimized to 4096 for multi-step agent reasoning)",
    )
    max_retries: int = Field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "3")),
        ge=1,
        le=5,
        description="Maximum retry attempts for LLM generation and tool executions (limit 2-3)",
    )
    is_thinking_model: Optional[bool] = Field(
        default=None,
        description="Flag to activate thinking/reasoning model middleware (<think> tags). Auto-detected if None.",
    )

    def resolve_is_thinking_model(self) -> bool:
        if self.is_thinking_model is not None:
            return self.is_thinking_model
        env_val = os.getenv("IS_THINKING_MODEL")
        if env_val is not None:
            return env_val.strip().lower() in ("true", "1", "yes")
        return is_thinking_model_name(self.model)


class PyMOTOConfig(BaseModel):
    """Configuration for pyMOTO 3D topology optimization."""

    voxel_size: float = Field(
        default_factory=lambda: float(os.getenv("VOXEL_SIZE", "3.0")),
        description="Voxel element dimension in mm for domain discretization (default 3.0mm).",
    )
    filter_radius: float = Field(
        default_factory=lambda: float(os.getenv("FILTER_RADIUS", "4.5")),
        description="Physical filter radius in mm (converted to voxel units internally via filter_radius / voxel_size).",
    )
    simp_penalty: float = Field(
        default_factory=lambda: float(os.getenv("SIMP_PENALTY", "3.0")),
        description="SIMP penalization exponent p (default 3.0).",
    )
    mma_max_iter: int = Field(
        default_factory=lambda: int(os.getenv("MMA_MAX_ITER", "30")),
        ge=5,
        le=200,
        description="Maximum solver iterations per optimization run.",
    )
    target_volfrac: float = Field(
        default_factory=lambda: float(os.getenv("TARGET_VOLFRAC", "0.35")),
        ge=0.05,
        le=0.95,
        description="Target solid volume fraction constraint.",
    )
    max_opt_iterations: int = Field(
        default_factory=lambda: int(os.getenv("MAX_OPT_ITERATIONS", "3")),
        ge=1,
        le=10,
        description="Maximum closed-loop optimization <-> FEA feedback iterations.",
    )
    target_fos: float = Field(
        default_factory=lambda: float(os.getenv("TARGET_FOS", "1.5")),
        description="Target Factor of Safety threshold.",
    )


class TopologyOptimizationConfig(BaseModel):
    """Configuration for comprehensive pyMOTO topology optimization."""

    formulation: str = Field(
        default="compliance",
        description="Problem formulation: 'compliance', 'multi_load', 'stress_constrained', 'thermal_compliance'.",
    )
    material_model: str = Field(
        default="SIMP",
        description="Material interpolation model: 'SIMP' or 'RAMP'.",
    )
    optimizer: str = Field(
        default="MMA",
        description="Optimization solver: 'MMA' (MMA2007), 'GCMMA', or 'OC' (Optimality Criteria).",
    )
    simp_penalty: float = Field(default=3.0, ge=1.0, le=6.0, description="SIMP exponent p.")
    ramp_q: float = Field(default=4.0, ge=0.0, le=10.0, description="RAMP penalization parameter q.")
    use_continuation: bool = Field(default=True, description="Enable penalization/projection continuation.")
    continuation_steps: int = Field(default=3, ge=1, le=10, description="Continuation phase count.")
    filter_type: str = Field(
        default="active_domain",
        description="Filtering type: 'active_domain', 'standard', 'heaviside', 'overhang'.",
    )
    filter_radius: float = Field(default=4.5, ge=0.5, description="Physical filter radius in mm.")
    heaviside_beta_init: float = Field(default=1.0, ge=0.1, description="Initial Heaviside steepness beta.")
    heaviside_beta_max: float = Field(default=8.0, ge=1.0, description="Maximum Heaviside steepness beta.")
    overhang_angle: float = Field(default=45.0, description="Overhang angle for additive manufacturing filter.")
    voxel_size: float = Field(default=3.0, ge=0.5, le=20.0, description="Voxel discretization size in mm.")
    target_volfrac: float = Field(default=0.35, ge=0.05, le=0.95, description="Target volume fraction.")
    applied_load_n: float = Field(default=500.0, description="Applied force magnitude in N.")
    load_direction: List[float] = Field(default_factory=lambda: [0.0, 0.0, -1.0], description="Applied load unit direction.")
    load_target_face: str = Field(default="top_face", description="Semantic loaded face: top_face, right_face, cantilever_tip, etc.")
    fixed_support_face: str = Field(default="bottom_face", description="Semantic fixed support face: bottom_face, left_face, etc.")
    multi_loads: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Optional definition of multiple load cases."
    )
    material_name: str = Field(default="aluminium_6061_t6", description="Material name or key.")
    e_modulus: float = Field(default=68900.0, description="Young's modulus E in MPa (mm-N-MPa unit system).")
    poisson_ratio: float = Field(default=0.33, description="Poisson's ratio nu.")
    yield_strength: float = Field(default=276.0, description="Yield strength in MPa.")
    thermal_conductivity: float = Field(default=167.0, description="Thermal conductivity k.")
    max_solver_iterations: int = Field(default=30, ge=5, le=200, description="Inner solver iterations.")
    move_limit: float = Field(default=0.1, ge=0.01, le=0.5, description="Solver step move limit.")
    convergence_tol: float = Field(default=1e-4, description="Relative objective & design-change tolerance.")
    # Functional classification, conservative CAD preservation & minimum feature control
    use_functional_classification: bool = Field(
        default=False,
        description="Enable 4-region functional CAD classification & protected element masks.",
    )
    use_expanded_domain: bool = Field(
        default=False,
        description="Expand optimization domain beyond original CAD envelope (False in conservative mode).",
    )
    radial_expansion_mm: float = Field(default=0.0, ge=0.0, le=25.0, description="Radial design envelope expansion (mm; 0 preserves original silhouette).")
    z_min_expansion_mm: float = Field(default=0.0, ge=0.0, le=15.0, description="Downward Z envelope expansion (mm).")
    z_max_expansion_mm: float = Field(default=0.0, ge=0.0, le=15.0, description="Upward Z envelope expansion (mm).")
    max_external_dimensions_mm: Optional[List[float]] = Field(
        default=None, description="Maximum permitted external dimensions [Lx, Ly, Lz] in mm."
    )
    preserve_outer_rim: bool = Field(
        default=True, description="Protect the circular outer rim and chamfers of the original flange."
    )
    total_retention_target: Optional[float] = Field(
        default=None,
        ge=0.40,
        le=0.99,
        description="Target total-component volume retention fraction (e.g., 0.95 = 5% removal, 0.90 = 10% removal).",
    )
    conservative_cad_reconstruction: bool = Field(
        default=False,
        description="Use OpenCASCADE B-Rep subtractive carving on the original STEP solid driven by pyMOTO density.",
    )
    min_member_size_mm: Optional[float] = Field(
        default=None, ge=0.5, description="Target minimum structural member thickness in mm."
    )
    use_robust_projection: bool = Field(
        default=False,
        description="Use eroded+blueprint two-field robust Heaviside projection for minimum member size control.",
    )
    enable_stress_constraint: bool = Field(
        default=False,
        description="Add P-norm relaxed von Mises stress constraint even during compliance optimization.",
    )
    target_fos: float = Field(default=2.0, ge=1.0, le=10.0, description="Target structural Factor of Safety.")
    displacement_limit_mm: Optional[float] = Field(
        default=None, ge=1e-4, description="Optional maximum allowable displacement magnitude constraint in mm."
    )
    use_hybrid_reconstruction: bool = Field(
        default=False,
        description="Use hybrid SDF + B-Rep functional-preserving geometry reconstruction.",
    )
    reconstruction_pitch_mm: float = Field(
        default=0.4, ge=0.15, le=1.5, description="Grid pitch (mm) for hybrid functional geometry reconstruction."
    )


def load_topology_config(
    config_source: Optional[Union[str, dict, TopologyOptimizationConfig]] = None,
) -> TopologyOptimizationConfig:
    """Loads and validates a TopologyOptimizationConfig from a JSON file, dict, or instance."""
    if config_source is None:
        return TopologyOptimizationConfig()
    if isinstance(config_source, TopologyOptimizationConfig):
        return config_source
    if isinstance(config_source, dict):
        return TopologyOptimizationConfig(**config_source)
    if isinstance(config_source, str):
        if not os.path.exists(config_source):
            candidate = os.path.join("configs", config_source)
            if os.path.exists(candidate):
                config_source = candidate
            else:
                raise FileNotFoundError(f"Configuration file not found at '{config_source}'")
        with open(config_source, "r", encoding="utf-8") as f:
            data = json.load(f)
        return TopologyOptimizationConfig(**data)
    raise TypeError(f"Unsupported config source type: {type(config_source)}")


class AgentSettings(BaseModel):
    """Overall settings for the manufacturing reasoning agent."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    pymoto: PyMOTOConfig = Field(default_factory=PyMOTOConfig)
    topology: TopologyOptimizationConfig = Field(default_factory=TopologyOptimizationConfig)
    mode: str = Field(default="full", description="Pipeline mode: 'full' or 'topology-only'.")
    config_path: Optional[str] = Field(default=None, description="Path to active JSON configuration.")
    output_dir: str = Field(
        default_factory=lambda: os.getenv("OUTPUT_DIR", "models"),
        description="Directory to save generated STL/G-Code models",
    )
    recursion_limit: int = Field(
        default_factory=lambda: int(os.getenv("AGENT_RECURSION_LIMIT", "30")),
        description="LangGraph agent max recursion limit.",
    )


# Module-level convenience constants & defaults (mm-N-MPa unit system)
DEFAULT_VOXEL_SIZE: float = float(os.getenv("VOXEL_SIZE", "3.0"))
DEFAULT_FILTER_RADIUS: float = float(os.getenv("FILTER_RADIUS", "4.5"))
TARGET_FOS: float = float(os.getenv("TARGET_FOS", "1.5"))
MAX_OPT_ITERATIONS: int = int(os.getenv("MAX_OPT_ITERATIONS", "3"))
MMA_MAX_ITER: int = int(os.getenv("MMA_MAX_ITER", "30"))
TARGET_VOLFRAC: float = float(os.getenv("TARGET_VOLFRAC", "0.35"))
OUTPUT_ROOT_DIR: str = os.getenv("OUTPUT_ROOT_DIR", "models/output")

# Default material constants (mm-N-MPa)
MATERIAL_E_MODULUS: float = 110000.0
MATERIAL_POISSON_RATIO: float = 0.34
MATERIAL_YIELD_STRENGTH: float = 880.0
MATERIAL_DENSITY: float = 4.43e-6
