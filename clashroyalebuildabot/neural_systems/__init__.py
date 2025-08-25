"""
Sistema Neural Integrado para Bot de Clash Royale
================================================

Este pacote contém todos os neurônios especializados que trabalham juntos
como um cérebro unificado para tomada de decisões inteligentes.

Neurônios Disponíveis:
- TemporalTrackingNeuron: Rastreamento temporal de unidades
- PatternLearningNeuron: Aprendizado de padrões e memória de longo prazo
- ScenarioSimulationNeuron: Simulação de cenários e predição de resultados
- TacticalPositioningNeuron: Posicionamento tático otimizado
- IntelligentCombosNeuron: Coordenação inteligente de combos
- EnemyMovementPredictionNeuron: Predição de movimentos inimigos
- NeuralBrainCore: Cérebro central que integra todos os neurônios
- NeuralIntegrator: Integrador principal com o bot original
"""

from .temporal_tracking import TemporalTrackingNeuron
from .pattern_learning import PatternLearningNeuron
from .scenario_simulation import ScenarioSimulationNeuron
from .tactical_positioning import TacticalPositioningNeuron
from .intelligent_combos import IntelligentCombosNeuron
from .enemy_movement_prediction import EnemyMovementPredictionNeuron
from .neural_brain_core import NeuralBrainCore
from .neural_integrator import NeuralIntegrator

__all__ = [
    'TemporalTrackingNeuron',
    'PatternLearningNeuron', 
    'ScenarioSimulationNeuron',
    'TacticalPositioningNeuron',
    'IntelligentCombosNeuron',
    'EnemyMovementPredictionNeuron',
    'NeuralBrainCore',
    'NeuralIntegrator'
]

__version__ = "1.0.0"
__author__ = "Manus AI"
__description__ = "Sistema Neural Integrado para Bot de Clash Royale"

