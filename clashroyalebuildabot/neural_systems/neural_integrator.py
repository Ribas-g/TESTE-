"""
Integrador Neural - Conecta Sistema Neural com Bot Original
==========================================================

Este módulo integra o sistema neural avançado com o bot original,
permitindo uma transição suave e compatibilidade total.
"""

import time
import threading
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from loguru import logger

from .neural_brain_core import NeuralBrainCore, BrainDecision
from clashroyalebuildabot.namespaces import State
from clashroyalebuildabot.namespaces.cards import Cards
from clashroyalebuildabot.actions.generic.action import Action


@dataclass
class NeuralGameState:
    """Estado do jogo convertido para formato neural"""
    # Informações básicas
    our_elixir: int
    enemy_elixir_estimate: int
    game_time: float
    
    # Unidades no campo
    our_units: List[Dict[str, Any]]
    enemy_units: List[Dict[str, Any]]
    
    # Cartas disponíveis
    available_cards: List[Cards]
    ready_cards: List[int]
    
    # HP das torres
    tower_hp: Dict[str, float]
    
    # Contexto adicional
    recent_plays: List[Dict[str, Any]]
    enemy_predictions: List[Dict[str, Any]]
    
    # Estado do jogo
    game_phase: str
    elixir_advantage: int
    threat_level: float
    opportunity_level: float


@dataclass
class NeuralAction:
    """Ação convertida do formato neural para o bot"""
    action_type: str  # 'play_card', 'wait', 'defend'
    card: Optional[Cards]
    position: Optional[Tuple[int, int]]
    confidence: float
    reasoning: List[str]
    timing_delay: float
    priority: float


class NeuralIntegrator:
    """Integrador principal entre sistema neural e bot original"""
    
    def __init__(self, config: Dict[str, Any] = None):
        # Configuração
        self.config = config or {}
        self.neural_enabled = self.config.get('neural_enabled', True)
        self.fallback_to_original = self.config.get('fallback_to_original', True)
        
        # Sistema neural
        self.brain: Optional[NeuralBrainCore] = None
        if self.neural_enabled:
            neural_config = self.config.get('neural_config', {}) if self.config else {}
            self.brain = NeuralBrainCore(neural_config)
            logger.info("Sistema Neural inicializado com sucesso")
        
        # Estado
        self.last_decision: Optional[NeuralAction] = None
        self.decision_history: List[NeuralAction] = []
        self.performance_metrics = {
            'neural_decisions': 0,
            'original_decisions': 0,
            'average_confidence': 0.0,
            'success_rate': 0.0
        }
        
        # Threading
        self.processing_lock = threading.Lock()
        self.last_processing_time = 0.0
        
        logger.info(f"Neural Integrator inicializado - Neural: {self.neural_enabled}")
    
    def process_game_state(self, original_state: State, available_actions: List[Action]) -> Optional[Action]:
        """
        Processa estado do jogo e retorna melhor ação
        Conecta sistema neural com bot original
        """
        try:
            # Verificar se sistema neural está disponível
            if not self.neural_enabled or not self.brain:
                return self._fallback_to_original(available_actions)
            
            # Converter estado para formato neural
            neural_state = self._convert_to_neural_state(original_state)
            
            # Processar com cérebro neural
            neural_decision = self._process_with_neural_brain(neural_state, available_actions)
            
            if neural_decision:
                # Converter decisão neural para ação do bot
                action = self._convert_neural_to_action(neural_decision, available_actions)
                
                # Registrar decisão
                self._record_decision(neural_decision, True)
                
                return action
            
            # Fallback para sistema original
            return self._fallback_to_original(available_actions)
            
        except Exception as e:
            logger.error(f"Erro no Neural Integrator: {e}")
            if self.fallback_to_original:
                return self._fallback_to_original(available_actions)
            return None
    
    def _convert_to_neural_state(self, original_state: State) -> NeuralGameState:
        """Converte estado original para formato neural"""
        
        # Verificar se estado é válido
        if original_state is None:
            logger.warning("Estado original é None, criando estado vazio")
            return NeuralGameState(
                our_elixir=0,
                enemy_elixir_estimate=0,
                game_time=time.time(),
                our_units=[],
                enemy_units=[],
                available_cards=[],
                ready_cards=[],
                tower_hp={'our_left': 1000, 'our_right': 1000, 'enemy_left': 1000, 'enemy_right': 1000},
                recent_plays=[],
                enemy_predictions=[],
                game_phase="unknown",
                elixir_advantage=0,
                threat_level=0.0,
                opportunity_level=0.0
            )
        
        # Converter unidades
        our_units = []
        if hasattr(original_state, 'allies') and original_state.allies:
            for unit in original_state.allies:
                our_units.append({
                    'name': unit.unit.name,
                    'position': (unit.position.tile_x, unit.position.tile_y),
                    'hp': getattr(unit, 'hp', 1.0),
                    'confidence': getattr(unit.position, 'confidence', 1.0),
                    'is_enemy': False
                })
        
        enemy_units = []
        if hasattr(original_state, 'enemies') and original_state.enemies:
            for unit in original_state.enemies:
                enemy_units.append({
                    'name': unit.unit.name,
                    'position': (unit.position.tile_x, unit.position.tile_y),
                    'hp': getattr(unit, 'hp', 1.0),
                    'confidence': getattr(unit.position, 'confidence', 1.0),
                    'is_enemy': True
                })
        
        # Converter cartas
        available_cards = []
        if hasattr(original_state, 'cards') and original_state.cards:
            for card in original_state.cards:
                if card and card != Cards.BLANK:
                    available_cards.append(card)
        
        # HP das torres
        tower_hp = {
            'our_left': 1000,
            'our_right': 1000,
            'enemy_left': 1000,
            'enemy_right': 1000
        }
        
        if hasattr(original_state, 'numbers') and original_state.numbers:
            # Tentar obter HP das torres
            for key in ['left_ally_princess_hp', 'right_ally_princess_hp', 'left_enemy_princess_hp', 'right_enemy_princess_hp']:
                tower_data = getattr(original_state.numbers, key, None)
                if tower_data and hasattr(tower_data, 'number'):
                    if 'ally' in key:
                        if 'left' in key:
                            tower_hp['our_left'] = tower_data.number
                        else:
                            tower_hp['our_right'] = tower_data.number
                    else:
                        if 'left' in key:
                            tower_hp['enemy_left'] = tower_data.number
                        else:
                            tower_hp['enemy_right'] = tower_data.number
        
        # Estado do jogo
        our_elixir = 0
        if original_state is not None and hasattr(original_state, 'numbers') and original_state.numbers:
            elixir_data = getattr(original_state.numbers, 'elixir', None)
            if elixir_data and hasattr(elixir_data, 'number'):
                our_elixir = elixir_data.number
        
        enemy_elixir_estimate = self._estimate_enemy_elixir(original_state) if original_state is not None else 5
        
        # Ready cards
        ready_cards = []
        if hasattr(original_state, 'ready') and original_state.ready:
            ready_cards = original_state.ready
        
        return NeuralGameState(
            our_elixir=our_elixir,
            enemy_elixir_estimate=enemy_elixir_estimate,
            game_time=time.time(),  # Simplificado
            our_units=our_units,
            enemy_units=enemy_units,
            available_cards=available_cards,
            ready_cards=ready_cards,
            tower_hp=tower_hp,
            recent_plays=[],  # Implementar histórico
            enemy_predictions=[],  # Implementar predições
            game_phase=self._determine_game_phase(our_elixir),
            elixir_advantage=our_elixir - enemy_elixir_estimate,
            threat_level=self._calculate_threat_level(original_state) if original_state else 0.0,
            opportunity_level=self._calculate_opportunity_level(original_state) if original_state else 0.0
        )
    
    def _process_with_neural_brain(self, neural_state: NeuralGameState, 
                                  available_actions: List[Action]) -> Optional[NeuralAction]:
        """Processa estado com cérebro neural"""
        
        try:
            # Verificar se não está processando muito rápido
            current_time = time.time()
            if current_time - self.last_processing_time < 0.1:  # Máximo 10 FPS
                return None
            
            self.last_processing_time = current_time
            
            # Converter NeuralGameState para dicionário para o cérebro
            game_state_dict = {
                'our_elixir': neural_state.our_elixir,
                'enemy_elixir_estimate': neural_state.enemy_elixir_estimate,
                'game_time': neural_state.game_time,
                'our_units': neural_state.our_units,
                'enemy_units': neural_state.enemy_units,
                'available_cards': neural_state.available_cards,
                'ready_cards': neural_state.ready_cards,
                'tower_hp': neural_state.tower_hp,
                'recent_plays': neural_state.recent_plays,
                'enemy_predictions': neural_state.enemy_predictions,
                'game_phase': neural_state.game_phase,
                'elixir_advantage': neural_state.elixir_advantage,
                'threat_level': neural_state.threat_level,
                'opportunity_level': neural_state.opportunity_level
            }
            
            # Processar com cérebro neural
            brain_decision = self.brain.process_game_state(game_state_dict)
            
            if brain_decision and isinstance(brain_decision, dict) and brain_decision.get('confidence', 0) > 0.5:
                # Converter decisão do cérebro para formato neural
                return self._convert_brain_decision(brain_decision)
            
            return None
            
        except Exception as e:
            logger.error(f"Erro no processamento neural: {e}")
            return None
    
    def _convert_brain_decision(self, brain_decision: Dict[str, Any]) -> NeuralAction:
        """Converte decisão do cérebro para formato neural"""
        
        action_data = brain_decision.get('action', {})
        
        return NeuralAction(
            action_type=action_data.get('action_type', 'play_card'),
            card=action_data.get('card'),
            position=action_data.get('position'),
            confidence=brain_decision.get('confidence', 0.5),
            reasoning=brain_decision.get('reasoning', []),
            timing_delay=action_data.get('timing_delay', 0.0),
            priority=action_data.get('priority', 0.5)
        )
    
    def _convert_neural_to_action(self, neural_action: NeuralAction, 
                                 available_actions: List[Action]) -> Optional[Action]:
        """Converte ação neural para ação do bot"""
        
        if neural_action.action_type == 'play_card' and neural_action.card:
            # Encontrar ação correspondente
            for action in available_actions:
                if action.CARD == neural_action.card:
                    # Se posição foi especificada, criar nova ação
                    if neural_action.position:
                        # Criar nova ação com posição específica
                        new_action = type(action)(
                            index=action.index,
                            tile_x=neural_action.position[0],
                            tile_y=neural_action.position[1]
                        )
                        return new_action
                    else:
                        return action
        
        # Se não encontrou ação específica, retornar melhor ação baseada em confiança
        if available_actions:
            return max(available_actions, key=lambda a: self._calculate_action_score(a, neural_action))
        
        return None
    
    def _calculate_action_score(self, action: Action, neural_action: NeuralAction) -> float:
        """Calcula score de uma ação baseado na decisão neural"""
        base_score = 0.5
        
        # Bonus se carta corresponde
        if action.CARD == neural_action.card:
            base_score += 0.3
        
        # Bonus baseado na confiança neural
        base_score += neural_action.confidence * 0.2
        
        return base_score
    
    def _fallback_to_original(self, available_actions: List[Action]) -> Optional[Action]:
        """Fallback para sistema original"""
        self.performance_metrics['original_decisions'] += 1
        
        if available_actions:
            # Retornar ação com maior score (sistema original)
            return max(available_actions, key=lambda a: a.calculate_score(self._get_current_state()))
        
        return None
    
    def _estimate_enemy_elixir(self, state: State) -> int:
        """Estima elixir do inimigo"""
        # Implementação simplificada
        if state is None or not hasattr(state, 'enemies'):
            return 5  # Valor padrão
        
        enemy_units = len(state.enemies) if state.enemies else 0
        
        if enemy_units == 0:
            return 8  # Provavelmente tem elixir alto
        elif enemy_units == 1:
            return 5
        elif enemy_units >= 2:
            return 2
        
        return 5  # Valor padrão
    
    def _determine_game_phase(self, elixir: int) -> str:
        """Determina fase do jogo"""
        if elixir <= 6:
            return "early"
        elif elixir <= 8:
            return "mid"
        else:
            return "late"
    
    def _calculate_threat_level(self, state: State) -> float:
        """Calcula nível de ameaça"""
        threat_score = 0.0
        
        if state is None or not hasattr(state, 'enemies') or not state.enemies:
            return 0.0
        
        # Unidades inimigas próximas das torres
        for enemy in state.enemies:
            if hasattr(enemy, 'position') and hasattr(enemy.position, 'tile_y'):
                if enemy.position.tile_y >= 10:  # Metade inferior
                    threat_score += 0.3
        
        # Unidades de alta prioridade
        high_priority = ['giant', 'golem', 'pekka', 'hog_rider']
        for enemy in state.enemies:
            if hasattr(enemy, 'unit') and hasattr(enemy.unit, 'name'):
                if any(unit in enemy.unit.name.lower() for unit in high_priority):
                    threat_score += 0.5
        
        return min(1.0, threat_score)
    
    def _calculate_opportunity_level(self, state: State) -> float:
        """Calcula nível de oportunidade"""
        opportunity_score = 0.0
        
        if state is None:
            return 0.0
        
        # Elixir alto
        if hasattr(state, 'numbers') and state.numbers and hasattr(state.numbers, 'elixir'):
            if hasattr(state.numbers.elixir, 'number') and state.numbers.elixir.number >= 8:
                opportunity_score += 0.3
        
        # Poucas unidades inimigas
        if hasattr(state, 'enemies') and state.enemies and len(state.enemies) <= 1:
            opportunity_score += 0.4
        
        # Cartas prontas
        if hasattr(state, 'ready') and state.ready and len(state.ready) >= 2:
            opportunity_score += 0.3
        
        return min(1.0, opportunity_score)
    
    def _record_decision(self, decision: NeuralAction, was_neural: bool):
        """Registra decisão tomada"""
        self.decision_history.append(decision)
        
        if was_neural:
            self.performance_metrics['neural_decisions'] += 1
        else:
            self.performance_metrics['original_decisions'] += 1
        
        # Manter apenas últimas 100 decisões
        if len(self.decision_history) > 100:
            self.decision_history = self.decision_history[-100:]
        
        # Atualizar métricas
        self._update_performance_metrics()
    
    def _update_performance_metrics(self):
        """Atualiza métricas de performance"""
        if self.decision_history:
            confidences = [d.confidence for d in self.decision_history]
            self.performance_metrics['average_confidence'] = sum(confidences) / len(confidences)
    
    def _get_current_state(self) -> Optional[State]:
        """Obtém estado atual (implementar se necessário)"""
        return None
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Retorna relatório de performance"""
        total_decisions = (self.performance_metrics['neural_decisions'] + 
                          self.performance_metrics['original_decisions'])
        
        neural_usage = 0.0
        if total_decisions > 0:
            neural_usage = self.performance_metrics['neural_decisions'] / total_decisions
        
        return {
            'neural_enabled': self.neural_enabled,
            'neural_usage_percentage': neural_usage * 100,
            'total_decisions': total_decisions,
            'neural_decisions': self.performance_metrics['neural_decisions'],
            'original_decisions': self.performance_metrics['original_decisions'],
            'average_confidence': self.performance_metrics['average_confidence'],
            'brain_status': self.brain.get_brain_status() if self.brain else None
        }
    
    def enable_neural(self, enabled: bool = True):
        """Ativa/desativa sistema neural"""
        self.neural_enabled = enabled
        logger.info(f"Sistema Neural {'ativado' if enabled else 'desativado'}")
    
    def update_config(self, new_config: Dict[str, Any]):
        """Atualiza configuração"""
        self.config.update(new_config)
        
        # Reconfigurar cérebro se necessário
        if self.brain and 'neural_config' in new_config:
            self.brain.update_config(new_config['neural_config'])
        
        logger.info("Configuração do Neural Integrator atualizada")
