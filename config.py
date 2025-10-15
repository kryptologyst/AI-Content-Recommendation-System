"""
Configuration system for the Content Recommendation System
Supports different environments and algorithm configurations
"""

import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
from pathlib import Path

@dataclass
class DatabaseConfig:
    """Database configuration"""
    use_mock_database: bool = True
    mock_database_path: str = "mock_database.py"
    # Future: Add real database configurations
    # database_url: str = ""
    # database_type: str = "postgresql"

@dataclass
class MLConfig:
    """Machine Learning configuration"""
    algorithm: str = "hybrid"  # "tfidf", "bert", "hybrid"
    top_k: int = 5
    min_similarity: float = 0.1
    bert_model: str = "all-MiniLM-L6-v2"
    tfidf_max_features: int = 5000
    tfidf_ngram_range: tuple = (1, 2)
    batch_size: int = 32
    use_gpu: bool = False

@dataclass
class UIConfig:
    """User Interface configuration"""
    theme: str = "light"
    page_title: str = "AI Content Recommendation System"
    page_icon: str = "🧠"
    layout: str = "wide"
    sidebar_state: str = "expanded"
    cache_timeout: int = 3600  # seconds

@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = None
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5

@dataclass
class AppConfig:
    """Main application configuration"""
    database: DatabaseConfig
    ml: MLConfig
    ui: UIConfig
    logging: LoggingConfig
    environment: str = "development"
    debug: bool = False

class ConfigManager:
    """Configuration manager for the application"""
    
    def __init__(self, config_path: str = "config.json"):
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> AppConfig:
        """Load configuration from file or create default"""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    config_data = json.load(f)
                return self._dict_to_config(config_data)
            except Exception as e:
                print(f"Error loading config: {e}, using defaults")
        
        return self._create_default_config()
    
    def _create_default_config(self) -> AppConfig:
        """Create default configuration"""
        return AppConfig(
            database=DatabaseConfig(),
            ml=MLConfig(),
            ui=UIConfig(),
            logging=LoggingConfig()
        )
    
    def _dict_to_config(self, data: Dict[str, Any]) -> AppConfig:
        """Convert dictionary to configuration object"""
        return AppConfig(
            database=DatabaseConfig(**data.get('database', {})),
            ml=MLConfig(**data.get('ml', {})),
            ui=UIConfig(**data.get('ui', {})),
            logging=LoggingConfig(**data.get('logging', {})),
            environment=data.get('environment', 'development'),
            debug=data.get('debug', False)
        )
    
    def save_config(self):
        """Save current configuration to file"""
        config_dict = {
            'database': asdict(self.config.database),
            'ml': asdict(self.config.ml),
            'ui': asdict(self.config.ui),
            'logging': asdict(self.config.logging),
            'environment': self.config.environment,
            'debug': self.config.debug
        }
        
        with open(self.config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def update_config(self, **kwargs):
        """Update configuration values"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                # Handle nested configurations
                for section in ['database', 'ml', 'ui', 'logging']:
                    if hasattr(self.config, section) and hasattr(getattr(self.config, section), key):
                        setattr(getattr(self.config, section), key, value)
                        break
    
    def get_config(self) -> AppConfig:
        """Get current configuration"""
        return self.config
    
    def create_environment_config(self, environment: str):
        """Create environment-specific configuration"""
        if environment == "production":
            self.config.ml.batch_size = 64
            self.config.ml.use_gpu = True
            self.config.ui.cache_timeout = 7200
            self.config.logging.level = "WARNING"
            self.config.debug = False
        elif environment == "testing":
            self.config.ml.top_k = 3
            self.config.ml.min_similarity = 0.05
            self.config.ui.cache_timeout = 60
            self.config.logging.level = "DEBUG"
            self.config.debug = True
        elif environment == "development":
            self.config.ml.top_k = 5
            self.config.ml.min_similarity = 0.1
            self.config.ui.cache_timeout = 300
            self.config.logging.level = "INFO"
            self.config.debug = True
        
        self.config.environment = environment
        self.save_config()

# Predefined configurations for different use cases
PRESET_CONFIGS = {
    "fast_tfidf": {
        "ml": {
            "algorithm": "tfidf",
            "top_k": 3,
            "tfidf_max_features": 1000
        }
    },
    "accurate_bert": {
        "ml": {
            "algorithm": "bert",
            "top_k": 10,
            "bert_model": "all-mpnet-base-v2",
            "min_similarity": 0.2
        }
    },
    "balanced_hybrid": {
        "ml": {
            "algorithm": "hybrid",
            "top_k": 5,
            "min_similarity": 0.15
        }
    },
    "research_mode": {
        "ml": {
            "algorithm": "hybrid",
            "top_k": 20,
            "min_similarity": 0.05,
            "bert_model": "all-mpnet-base-v2"
        },
        "ui": {
            "cache_timeout": 1800
        }
    }
}

def load_preset_config(preset_name: str) -> AppConfig:
    """Load a predefined configuration preset"""
    if preset_name not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset: {preset_name}")
    
    config_manager = ConfigManager()
    preset_data = PRESET_CONFIGS[preset_name]
    
    # Apply preset configuration
    for section, values in preset_data.items():
        if hasattr(config_manager.config, section):
            section_config = getattr(config_manager.config, section)
            for key, value in values.items():
                if hasattr(section_config, key):
                    setattr(section_config, key, value)
    
    return config_manager.config

# Environment variable support
def load_from_env() -> Dict[str, Any]:
    """Load configuration from environment variables"""
    env_config = {}
    
    # Database configuration
    if os.getenv("USE_MOCK_DATABASE"):
        env_config["database"] = {
            "use_mock_database": os.getenv("USE_MOCK_DATABASE").lower() == "true"
        }
    
    # ML configuration
    ml_config = {}
    if os.getenv("ML_ALGORITHM"):
        ml_config["algorithm"] = os.getenv("ML_ALGORITHM")
    if os.getenv("BERT_MODEL"):
        ml_config["bert_model"] = os.getenv("BERT_MODEL")
    if os.getenv("TOP_K"):
        ml_config["top_k"] = int(os.getenv("TOP_K"))
    if os.getenv("USE_GPU"):
        ml_config["use_gpu"] = os.getenv("USE_GPU").lower() == "true"
    
    if ml_config:
        env_config["ml"] = ml_config
    
    # UI configuration
    ui_config = {}
    if os.getenv("PAGE_TITLE"):
        ui_config["page_title"] = os.getenv("PAGE_TITLE")
    if os.getenv("CACHE_TIMEOUT"):
        ui_config["cache_timeout"] = int(os.getenv("CACHE_TIMEOUT"))
    
    if ui_config:
        env_config["ui"] = ui_config
    
    return env_config

# Example usage and testing
if __name__ == "__main__":
    # Test configuration manager
    config_manager = ConfigManager("test_config.json")
    
    print("Default Configuration:")
    print(f"Algorithm: {config_manager.config.ml.algorithm}")
    print(f"Top K: {config_manager.config.ml.top_k}")
    print(f"Environment: {config_manager.config.environment}")
    
    # Test preset configurations
    print("\nTesting Preset Configurations:")
    for preset_name in PRESET_CONFIGS.keys():
        try:
            preset_config = load_preset_config(preset_name)
            print(f"{preset_name}: {preset_config.ml.algorithm} (top_k={preset_config.ml.top_k})")
        except Exception as e:
            print(f"Error loading {preset_name}: {e}")
    
    # Test environment configuration
    print("\nTesting Environment Configurations:")
    for env in ["development", "testing", "production"]:
        config_manager.create_environment_config(env)
        print(f"{env}: {config_manager.config.ml.algorithm} (debug={config_manager.config.debug})")
    
    # Clean up test file
    if Path("test_config.json").exists():
        Path("test_config.json").unlink()
        print("\nTest configuration file cleaned up.")
