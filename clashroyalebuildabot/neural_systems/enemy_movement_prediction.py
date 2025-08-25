"""
Sistema de Predição de Movimento Inimigo - Córtex Temporal (Antecipação)
======================================================================

Este sistema funciona como o córtex temporal do cérebro do bot,
antecipando movimentos e ações do oponente antes que aconteçam.
"""

from typing import Dict, List, Optional, Tuple, Set, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import numpy as np
from collections import defaultdict, deque

from clashroyalebuildabot import Cards


class PredictionType(Enum):
    """Tipos de predição"""
    CARD_PLAY = "card_play"           # Predição de próxima carta
    POSITION_CHOICE = "position"      # Predição de posição
    TIMING = "timing"                 # Predição de timing
    STRATEGY_SHIFT = "strategy"       # Mudança de estratégia
    ELIXIR_SPENDING = "elixir"        # Padrão de gasto de elixir
    DEFENSIVE_RESPONSE = "defense"    # Resposta defensiva
    COUNTER_ATTACK = "counter"        # Contra-ataque


class ConfidenceLevel(Enum):
    """Níveis de confiança na predição"""
    VERY_LOW = 0.2
    LOW = 0.4
    MEDIUM = 0.6
    HIGH = 0.8
    VERY_HIGH = 0.9


class ThreatLevel(Enum):
    """Níveis de ameaça preditos"""
    MINIMAL = 0.1
    LOW = 0.3
    MODERATE = 0.5
    HIGH = 0.7
    CRITICAL = 0.9


@dataclass
class EnemyAction:
    """Ação inimiga observada"""
    timestamp: float
    action_type: str  # "play_card", "wait", "cycle"
    card: Optional[Cards] = None
    position: Optional[Tuple[float, float]] = None
    elixir_cost: int = 0
    context: Dict[str, Any] = field(default_factory=dict)
    
    # Análise da ação
    was_reactive: bool = False  # Reação a nossa ação
    was_proactive: bool = False  # Ação proativa
    effectiveness: float = 0.0  # Quão eficaz foi (0-1)


@dataclass
class BehaviorPattern:
    """Padrão de comportamento identificado"""
    pattern_id: str
    pattern_type: str
    description: str
    
    # Dados do padrão
    trigger_conditions: List[str] = field(default_factory=list)
    typical_responses: List[Cards] = field(default_factory=list)
    timing_pattern: List[float] = field(default_factory=list)
    position_preferences: List[Tuple[float, float]] = field(default_factory=list)
    
    # Estatísticas
    occurrences: int = 0
    success_rate: float = 0.0
    confidence: float = 0.0
    last_seen: float = 0.0
    
    # Contexto
    game_phases: Set[str] = field(default_factory=set)
    elixir_ranges: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class MovementPrediction:
    """Predição de movimento/ação inimiga"""
    prediction_id: str
    prediction_type: PredictionType
    timestamp: float
    
    # Predição específica
    predicted_card: Optional[Cards] = None
    predicted_position: Optional[Tuple[float, float]] = None
    predicted_timing: float = 0.0  # Segundos até a ação
    
    # Confiança e contexto
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    threat_level: ThreatLevel = ThreatLevel.MODERATE
    
    # Justificativa
    reasoning: List[str] = field(default_factory=list)
    supporting_patterns: List[str] = field(default_factory=list)
    
    # Dados de suporte
    probability_distribution: Dict[Cards, float] = field(default_factory=dict)
    alternative_scenarios: List[Dict[str, Any]] = field(default_factory=list)
    
    # Validação
    was_correct: Optional[bool] = None
    actual_action: Optional[EnemyAction] = None
    accuracy_score: float = 0.0


@dataclass
class EnemyProfile:
    """Perfil comportamental do inimigo"""
    player_id: str
    
    # Características gerais
    playstyle: str = "unknown"  # aggressive, defensive, balanced, etc.
    skill_level: float = 0.5    # Estimativa de skill (0-1)
    adaptability: float = 0.5   # Quão adaptável é (0-1)
    
    # Padrões identificados
    behavior_patterns: Dict[str, BehaviorPattern] = field(default_factory=dict)
    card_preferences: Dict[Cards, float] = field(default_factory=dict)
    position_heatmap: np.ndarray = field(default_factory=lambda: np.zeros((32, 18)))
    
    # Timing patterns
    reaction_times: List[float] = field(default_factory=list)
    elixir_spending_patterns: List[Dict[str, Any]] = field(default_factory=list)
    
    # Estratégias observadas
    preferred_combos: List[str] = field(default_factory=list)
    defensive_tendencies: Dict[Cards, List[Cards]] = field(default_factory=dict)
    
    # Estatísticas
    total_actions: int = 0
    successful_predictions: int = 0
    prediction_accuracy: float = 0.0
    
    # Evolução temporal
    behavior_evolution: List[Dict[str, Any]] = field(default_factory=list)
    adaptation_events: List[Dict[str, Any]] = field(default_factory=list)


class EnemyMovementPredictionNeuron:
    """Sistema principal de predição de movimento inimigo - Córtex Temporal"""
    
    def __init__(self, brain_interface):
        # Interface com o cérebro principal
        self.brain = brain_interface
        
        # Perfil do inimigo atual
        self.current_enemy_profile: Optional[EnemyProfile] = None
        
        # Histórico de ações inimigas
        self.enemy_action_history: deque = deque(maxlen=200)
        
        # Predições ativas
        self.active_predictions: List[MovementPrediction] = []
        
        # Base de conhecimento
        self.behavior_database = self._initialize_behavior_database()
        self.card_interaction_matrix = self._initialize_interaction_matrix()
        
        # Sistema de aprendizado
        self.pattern_recognition_engine = PatternRecognitionEngine()
        self.prediction_accuracy_tracker = PredictionAccuracyTracker()
        
        # Configurações
        self.prediction_horizon = 8.0  # Predizer até 8 segundos no futuro
        self.min_confidence_threshold = 0.4
        self.max_active_predictions = 10
        
        # Cache de análises
        self.analysis_cache: Dict[str, Any] = {}
        self.cache_timestamp = 0.0
        self.cache_duration = 1.0
        
        # Métricas de performance
        self.total_predictions = 0
        self.correct_predictions = 0
        self.overall_accuracy = 0.0
    
    def analyze_enemy_behavior(self, current_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analisa comportamento inimigo e gera predições
        
        Args:
            current_context: Contexto atual do jogo
            
        Returns:
            Análise comportamental e predições
        """
        
        # Atualizar perfil do inimigo
        if not self.current_enemy_profile:
            self.current_enemy_profile = EnemyProfile(
                player_id=current_context.get('enemy_id', 'unknown')
            )
        
        # Registrar ações inimigas recentes
        self._update_enemy_action_history(current_context)
        
        # Identificar padrões comportamentais
        new_patterns = self._identify_behavior_patterns()
        
        # Gerar predições
        predictions = self._generate_movement_predictions(current_context)
        
        # Validar predições anteriores
        self._validate_previous_predictions(current_context)
        
        # Atualizar perfil
        self._update_enemy_profile(new_patterns)
        
        # Preparar análise completa
        analysis = {
            'enemy_profile': self._serialize_enemy_profile(),
            'active_predictions': [self._serialize_prediction(p) for p in predictions],
            'behavior_patterns': new_patterns,
            'threat_assessment': self._assess_current_threats(current_context),
            'recommended_preparations': self._recommend_preparations(predictions),
            'confidence_metrics': self._calculate_confidence_metrics()
        }
        
        # Comunicar com outros neurônios
        self._communicate_predictions(analysis)
        
        return analysis
    
    def _generate_movement_predictions(self, context: Dict[str, Any]) -> List[MovementPrediction]:
        """Gera predições de movimento baseadas no contexto atual"""
        
        predictions = []
        current_time = time.time()
        
        # Predição de próxima carta
        card_prediction = self._predict_next_card(context)
        if card_prediction:
            predictions.append(card_prediction)
        
        # Predição de posicionamento
        position_prediction = self._predict_positioning_choice(context)
        if position_prediction:
            predictions.append(position_prediction)
        
        # Predição de timing
        timing_prediction = self._predict_action_timing(context)
        if timing_prediction:
            predictions.append(timing_prediction)
        
        # Predição de resposta defensiva
        if self._should_predict_defensive_response(context):
            defense_prediction = self._predict_defensive_response(context)
            if defense_prediction:
                predictions.append(defense_prediction)
        
        # Predição de contra-ataque
        if self._should_predict_counter_attack(context):
            counter_prediction = self._predict_counter_attack(context)
            if counter_prediction:
                predictions.append(counter_prediction)
        
        # Filtrar predições de baixa confiança
        high_confidence_predictions = [
            p for p in predictions 
            if p.confidence.value >= self.min_confidence_threshold
        ]
        
        # Limitar número de predições ativas
        self.active_predictions = high_confidence_predictions[:self.max_active_predictions]
        
        return self.active_predictions
    
    def _predict_next_card(self, context: Dict[str, Any]) -> Optional[MovementPrediction]:
        """Prediz próxima carta que o inimigo jogará"""
        
        if not self.current_enemy_profile:
            return None
        
        # Analisar padrão de cartas recentes
        recent_cards = [action.card for action in list(self.enemy_action_history)[-8:] 
                       if action.card]
        
        if len(recent_cards) < 3:
            return None
        
        # Calcular probabilidades baseadas em padrões
        card_probabilities = {}
        
        # Análise de sequências
        for pattern in self.current_enemy_profile.behavior_patterns.values():
            if pattern.pattern_type == "card_sequence":
                # Verificar se sequência atual corresponde ao padrão
                if self._matches_sequence_pattern(recent_cards, pattern):
                    for card in pattern.typical_responses:
                        card_probabilities[card] = card_probabilities.get(card, 0) + pattern.confidence
        
        # Análise de preferências
        for card, preference in self.current_enemy_profile.card_preferences.items():
            card_probabilities[card] = card_probabilities.get(card, 0) + preference * 0.3
        
        # Análise contextual
        enemy_elixir = context.get('enemy_elixir', 5)
        our_threats = context.get('our_threats', [])
        
        # Ajustar probabilidades baseado no elixir
        for card in list(card_probabilities.keys()):
            card_cost = self._get_card_cost(card)
            if card_cost > enemy_elixir:
                card_probabilities[card] *= 0.1  # Muito improvável
            elif card_cost == enemy_elixir:
                card_probabilities[card] *= 1.2  # Mais provável
        
        # Ajustar baseado em ameaças
        for threat in our_threats:
            threat_card = threat.get('card')
            if threat_card:
                counters = self._get_card_counters(threat_card)
                for counter in counters:
                    if counter in card_probabilities:
                        card_probabilities[counter] *= 1.5
        
        if not card_probabilities:
            return None
        
        # Encontrar carta mais provável
        most_likely_card = max(card_probabilities.items(), key=lambda x: x[1])
        
        if most_likely_card[1] < 0.3:  # Confiança muito baixa
            return None
        
        # Calcular confiança
        confidence = min(0.9, most_likely_card[1])
        confidence_level = self._convert_to_confidence_level(confidence)
        
        # Criar predição
        prediction = MovementPrediction(
            prediction_id=f"card_{time.time()}",
            prediction_type=PredictionType.CARD_PLAY,
            timestamp=time.time(),
            predicted_card=most_likely_card[0],
            predicted_timing=self._estimate_card_timing(context),
            confidence=confidence_level,
            threat_level=self._assess_card_threat(most_likely_card[0], context),
            probability_distribution=card_probabilities,
            reasoning=[
                f"Baseado em padrões de sequência",
                f"Preferência histórica: {self.current_enemy_profile.card_preferences.get(most_likely_card[0], 0):.2f}",
                f"Contexto de elixir: {enemy_elixir}",
                f"Resposta a ameaças: {len(our_threats)}"
            ]
        )
        
        return prediction
    
    def _predict_positioning_choice(self, context: Dict[str, Any]) -> Optional[MovementPrediction]:
        """Prediz onde o inimigo posicionará próxima carta"""
        
        if not self.current_enemy_profile:
            return None
        
        # Analisar heatmap de posições
        heatmap = self.current_enemy_profile.position_heatmap
        
        # Encontrar posições mais prováveis
        hot_spots = []
        for y in range(32):
            for x in range(18):
                if heatmap[y, x] > 0.3:  # Posição frequentemente usada
                    hot_spots.append(((x, y), heatmap[y, x]))
        
        if not hot_spots:
            return None
        
        # Ordenar por probabilidade
        hot_spots.sort(key=lambda x: x[1], reverse=True)
        
        # Ajustar baseado no contexto atual
        our_units = context.get('our_units', [])
        enemy_units = context.get('enemy_units', [])
        
        adjusted_spots = []
        for (x, y), probability in hot_spots[:5]:  # Top 5 posições
            # Ajustar baseado na proximidade de unidades
            adjustment = 1.0
            
            for unit in our_units:
                if hasattr(unit, 'position') and unit.position:
                    distance = math.sqrt((x - unit.position[0])**2 + (y - unit.position[1])**2)
                    if distance < 3.0:  # Próximo às nossas unidades
                        if unit.get('role') == 'threat':
                            adjustment *= 1.3  # Mais provável atacar ameaças
                        else:
                            adjustment *= 0.8
            
            adjusted_probability = probability * adjustment
            adjusted_spots.append(((x, y), adjusted_probability))
        
        if not adjusted_spots:
            return None
        
        # Posição mais provável
        best_position, best_probability = max(adjusted_spots, key=lambda x: x[1])
        
        confidence = min(0.8, best_probability)
        confidence_level = self._convert_to_confidence_level(confidence)
        
        prediction = MovementPrediction(
            prediction_id=f"position_{time.time()}",
            prediction_type=PredictionType.POSITION_CHOICE,
            timestamp=time.time(),
            predicted_position=best_position,
            confidence=confidence_level,
            reasoning=[
                f"Baseado em heatmap histórico",
                f"Probabilidade base: {best_probability:.2f}",
                f"Ajustado por contexto atual"
            ]
        )
        
        return prediction
    
    def _predict_action_timing(self, context: Dict[str, Any]) -> Optional[MovementPrediction]:
        """Prediz quando o inimigo agirá"""
        
        if not self.current_enemy_profile or len(self.current_enemy_profile.reaction_times) < 3:
            return None
        
        # Analisar tempos de reação históricos
        reaction_times = self.current_enemy_profile.reaction_times[-10:]  # Últimas 10
        avg_reaction_time = sum(reaction_times) / len(reaction_times)
        
        # Considerar contexto atual
        enemy_elixir = context.get('enemy_elixir', 5)
        our_pressure = context.get('pressure_level', 0.5)
        
        # Ajustar timing baseado no elixir
        if enemy_elixir >= 8:
            predicted_timing = avg_reaction_time * 0.7  # Mais rápido com muito elixir
        elif enemy_elixir <= 3:
            predicted_timing = avg_reaction_time * 1.5  # Mais lento com pouco elixir
        else:
            predicted_timing = avg_reaction_time
        
        # Ajustar baseado na pressão
        if our_pressure > 0.7:
            predicted_timing *= 0.8  # Reação mais rápida sob pressão
        
        confidence = 0.6 if len(reaction_times) >= 5 else 0.4
        confidence_level = self._convert_to_confidence_level(confidence)
        
        prediction = MovementPrediction(
            prediction_id=f"timing_{time.time()}",
            prediction_type=PredictionType.TIMING,
            timestamp=time.time(),
            predicted_timing=predicted_timing,
            confidence=confidence_level,
            reasoning=[
                f"Tempo médio de reação: {avg_reaction_time:.1f}s",
                f"Elixir inimigo: {enemy_elixir}",
                f"Nível de pressão: {our_pressure:.2f}"
            ]
        )
        
        return prediction
    
    def _predict_defensive_response(self, context: Dict[str, Any]) -> Optional[MovementPrediction]:
        """Prediz resposta defensiva do inimigo"""
        
        our_threats = context.get('our_threats', [])
        if not our_threats or not self.current_enemy_profile:
            return None
        
        # Analisar tendências defensivas
        defensive_responses = {}
        
        for threat in our_threats:
            threat_card = threat.get('card')
            if threat_card in self.current_enemy_profile.defensive_tendencies:
                responses = self.current_enemy_profile.defensive_tendencies[threat_card]
                for response in responses:
                    defensive_responses[response] = defensive_responses.get(response, 0) + 1
        
        if not defensive_responses:
            return None
        
        # Carta defensiva mais provável
        most_likely_defense = max(defensive_responses.items(), key=lambda x: x[1])
        
        # Calcular confiança baseada na frequência
        total_responses = sum(defensive_responses.values())
        confidence = most_likely_defense[1] / total_responses
        confidence_level = self._convert_to_confidence_level(confidence)
        
        # Estimar posição defensiva
        threat_positions = [threat.get('position') for threat in our_threats if threat.get('position')]
        if threat_positions:
            # Posição entre ameaças e torres inimigas
            avg_threat_x = sum(pos[0] for pos in threat_positions) / len(threat_positions)
            avg_threat_y = sum(pos[1] for pos in threat_positions) / len(threat_positions)
            
            # Posição defensiva (mais próxima das torres inimigas)
            defensive_x = avg_threat_x
            defensive_y = min(28, avg_threat_y + 3)
            predicted_position = (defensive_x, defensive_y)
        else:
            predicted_position = None
        
        prediction = MovementPrediction(
            prediction_id=f"defense_{time.time()}",
            prediction_type=PredictionType.DEFENSIVE_RESPONSE,
            timestamp=time.time(),
            predicted_card=most_likely_defense[0],
            predicted_position=predicted_position,
            predicted_timing=1.5,  # Resposta defensiva típica
            confidence=confidence_level,
            threat_level=ThreatLevel.HIGH,  # Defesa é sempre importante
            reasoning=[
                f"Resposta histórica a {[t.get('card', 'unknown') for t in our_threats]}",
                f"Confiança baseada em {total_responses} observações",
                f"Carta mais provável: {most_likely_defense[0].name}"
            ]
        )
        
        return prediction
    
    def _predict_counter_attack(self, context: Dict[str, Any]) -> Optional[MovementPrediction]:
        """Prediz contra-ataque inimigo"""
        
        our_elixir = context.get('our_elixir', 5)
        enemy_elixir = context.get('enemy_elixir', 5)
        
        # Contra-ataque é mais provável quando inimigo tem vantagem de elixir
        if enemy_elixir <= our_elixir:
            return None
        
        if not self.current_enemy_profile:
            return None
        
        # Analisar padrões de contra-ataque
        counter_patterns = [p for p in self.current_enemy_profile.behavior_patterns.values() 
                          if p.pattern_type == "counter_attack"]
        
        if not counter_patterns:
            return None
        
        # Padrão mais confiável
        best_pattern = max(counter_patterns, key=lambda x: x.confidence)
        
        if best_pattern.confidence < 0.4:
            return None
        
        # Carta de contra-ataque mais provável
        if best_pattern.typical_responses:
            predicted_card = best_pattern.typical_responses[0]
        else:
            # Fallback para cartas de ataque rápido
            fast_attack_cards = [Cards.HOG_RIDER, Cards.BALLOON, Cards.MINER]
            available_cards = [card for card in fast_attack_cards 
                             if self._get_card_cost(card) <= enemy_elixir]
            if available_cards:
                predicted_card = available_cards[0]
            else:
                return None
        
        # Posição típica de contra-ataque (ponte oposta)
        our_last_attack_side = context.get('our_last_attack_side', 'left')
        if our_last_attack_side == 'left':
            predicted_position = (14.5, 16)  # Ponte direita
        else:
            predicted_position = (3.5, 16)   # Ponte esquerda
        
        confidence_level = self._convert_to_confidence_level(best_pattern.confidence)
        
        prediction = MovementPrediction(
            prediction_id=f"counter_{time.time()}",
            prediction_type=PredictionType.COUNTER_ATTACK,
            timestamp=time.time(),
            predicted_card=predicted_card,
            predicted_position=predicted_position,
            predicted_timing=2.0,
            confidence=confidence_level,
            threat_level=ThreatLevel.HIGH,
            reasoning=[
                f"Vantagem de elixir inimiga: {enemy_elixir - our_elixir}",
                f"Padrão histórico: {best_pattern.description}",
                f"Confiança do padrão: {best_pattern.confidence:.2f}"
            ]
        )
        
        return prediction
    
    def _identify_behavior_patterns(self) -> List[BehaviorPattern]:
        """Identifica novos padrões comportamentais"""
        
        if len(self.enemy_action_history) < 10:
            return []
        
        new_patterns = []
        
        # Padrão de sequência de cartas
        card_sequence_pattern = self._identify_card_sequence_patterns()
        if card_sequence_pattern:
            new_patterns.append(card_sequence_pattern)
        
        # Padrão de timing
        timing_pattern = self._identify_timing_patterns()
        if timing_pattern:
            new_patterns.append(timing_pattern)
        
        # Padrão de posicionamento
        positioning_pattern = self._identify_positioning_patterns()
        if positioning_pattern:
            new_patterns.append(positioning_pattern)
        
        # Padrão de resposta defensiva
        defensive_pattern = self._identify_defensive_patterns()
        if defensive_pattern:
            new_patterns.append(defensive_pattern)
        
        return new_patterns
    
    def _identify_card_sequence_patterns(self) -> Optional[BehaviorPattern]:
        """Identifica padrões de sequência de cartas"""
        
        recent_actions = list(self.enemy_action_history)[-20:]
        card_sequences = []
        
        # Extrair sequências de 3 cartas
        for i in range(len(recent_actions) - 2):
            sequence = []
            for j in range(3):
                if recent_actions[i + j].card:
                    sequence.append(recent_actions[i + j].card)
            
            if len(sequence) == 3:
                card_sequences.append(sequence)
        
        if len(card_sequences) < 3:
            return None
        
        # Encontrar sequência mais comum
        sequence_counts = defaultdict(int)
        for seq in card_sequences:
            seq_key = tuple(seq)
            sequence_counts[seq_key] += 1
        
        if not sequence_counts:
            return None
        
        most_common_seq, count = max(sequence_counts.items(), key=lambda x: x[1])
        
        if count < 2:  # Precisa aparecer pelo menos 2 vezes
            return None
        
        confidence = min(0.8, count / len(card_sequences))
        
        pattern = BehaviorPattern(
            pattern_id=f"card_seq_{time.time()}",
            pattern_type="card_sequence",
            description=f"Sequência comum: {' -> '.join(card.name for card in most_common_seq)}",
            typical_responses=list(most_common_seq),
            occurrences=count,
            confidence=confidence,
            last_seen=time.time()
        )
        
        return pattern
    
    def _identify_timing_patterns(self) -> Optional[BehaviorPattern]:
        """Identifica padrões de timing"""
        
        recent_actions = list(self.enemy_action_history)[-15:]
        
        if len(recent_actions) < 5:
            return None
        
        # Calcular intervalos entre ações
        intervals = []
        for i in range(1, len(recent_actions)):
            interval = recent_actions[i].timestamp - recent_actions[i-1].timestamp
            intervals.append(interval)
        
        if not intervals:
            return None
        
        # Analisar padrão de timing
        avg_interval = sum(intervals) / len(intervals)
        std_deviation = np.std(intervals)
        
        # Padrão consistente se desvio padrão é baixo
        consistency = max(0, 1.0 - (std_deviation / avg_interval))
        
        if consistency < 0.6:
            return None
        
        pattern = BehaviorPattern(
            pattern_id=f"timing_{time.time()}",
            pattern_type="timing",
            description=f"Timing consistente: {avg_interval:.1f}s ± {std_deviation:.1f}s",
            timing_pattern=[avg_interval, std_deviation],
            confidence=consistency,
            occurrences=len(intervals),
            last_seen=time.time()
        )
        
        return pattern
    
    def _identify_positioning_patterns(self) -> Optional[BehaviorPattern]:
        """Identifica padrões de posicionamento"""
        
        recent_actions = [action for action in self.enemy_action_history 
                         if action.position and action.card][-10:]
        
        if len(recent_actions) < 5:
            return None
        
        # Agrupar posições por carta
        card_positions = defaultdict(list)
        for action in recent_actions:
            card_positions[action.card].append(action.position)
        
        # Encontrar carta com posicionamento mais consistente
        most_consistent_card = None
        best_consistency = 0
        
        for card, positions in card_positions.items():
            if len(positions) < 3:
                continue
            
            # Calcular consistência (proximidade das posições)
            avg_x = sum(pos[0] for pos in positions) / len(positions)
            avg_y = sum(pos[1] for pos in positions) / len(positions)
            
            distances = [math.sqrt((pos[0] - avg_x)**2 + (pos[1] - avg_y)**2) 
                        for pos in positions]
            avg_distance = sum(distances) / len(distances)
            
            consistency = max(0, 1.0 - (avg_distance / 5.0))  # Normalizar por 5 tiles
            
            if consistency > best_consistency:
                best_consistency = consistency
                most_consistent_card = card
        
        if best_consistency < 0.6:
            return None
        
        preferred_positions = card_positions[most_consistent_card]
        
        pattern = BehaviorPattern(
            pattern_id=f"positioning_{time.time()}",
            pattern_type="positioning",
            description=f"Posicionamento consistente para {most_consistent_card.name}",
            typical_responses=[most_consistent_card],
            position_preferences=preferred_positions,
            confidence=best_consistency,
            occurrences=len(preferred_positions),
            last_seen=time.time()
        )
        
        return pattern
    
    def _identify_defensive_patterns(self) -> Optional[BehaviorPattern]:
        """Identifica padrões de resposta defensiva"""
        
        # Analisar ações defensivas (implementação simplificada)
        defensive_actions = [action for action in self.enemy_action_history 
                           if self._is_defensive_action(action)][-10:]
        
        if len(defensive_actions) < 3:
            return None
        
        # Identificar cartas defensivas mais usadas
        defensive_cards = [action.card for action in defensive_actions if action.card]
        
        if not defensive_cards:
            return None
        
        card_counts = defaultdict(int)
        for card in defensive_cards:
            card_counts[card] += 1
        
        most_used_defense = max(card_counts.items(), key=lambda x: x[1])
        
        confidence = most_used_defense[1] / len(defensive_cards)
        
        pattern = BehaviorPattern(
            pattern_id=f"defense_{time.time()}",
            pattern_type="defensive",
            description=f"Defesa preferida: {most_used_defense[0].name}",
            typical_responses=[most_used_defense[0]],
            confidence=confidence,
            occurrences=most_used_defense[1],
            last_seen=time.time()
        )
        
        return pattern
    
    def _validate_previous_predictions(self, context: Dict[str, Any]):
        """Valida predições anteriores e atualiza métricas"""
        
        current_time = time.time()
        predictions_to_remove = []
        
        for prediction in self.active_predictions:
            # Verificar se predição expirou
            time_elapsed = current_time - prediction.timestamp
            
            if time_elapsed > prediction.predicted_timing + 2.0:  # 2s de tolerância
                # Predição expirou, marcar como incorreta
                prediction.was_correct = False
                prediction.accuracy_score = 0.0
                predictions_to_remove.append(prediction)
                
                # Atualizar métricas
                self.total_predictions += 1
                self._update_accuracy_metrics()
                
            else:
                # Verificar se predição se realizou
                if self._check_prediction_accuracy(prediction, context):
                    prediction.was_correct = True
                    prediction.accuracy_score = self._calculate_prediction_accuracy(prediction, context)
                    predictions_to_remove.append(prediction)
                    
                    # Atualizar métricas
                    self.total_predictions += 1
                    if prediction.was_correct:
                        self.correct_predictions += 1
                    
                    self._update_accuracy_metrics()
        
        # Remover predições validadas
        for prediction in predictions_to_remove:
            self.active_predictions.remove(prediction)
    
    def _check_prediction_accuracy(self, prediction: MovementPrediction, 
                                 context: Dict[str, Any]) -> bool:
        """Verifica se uma predição se realizou"""
        
        recent_enemy_actions = context.get('recent_enemy_actions', [])
        
        for action in recent_enemy_actions:
            if prediction.prediction_type == PredictionType.CARD_PLAY:
                if action.get('card') == prediction.predicted_card:
                    return True
            
            elif prediction.prediction_type == PredictionType.POSITION_CHOICE:
                if action.get('position') and prediction.predicted_position:
                    distance = math.sqrt(
                        (action['position'][0] - prediction.predicted_position[0])**2 +
                        (action['position'][1] - prediction.predicted_position[1])**2
                    )
                    if distance < 2.0:  # Tolerância de 2 tiles
                        return True
        
        return False
    
    def _calculate_prediction_accuracy(self, prediction: MovementPrediction, 
                                     context: Dict[str, Any]) -> float:
        """Calcula precisão de uma predição"""
        
        # Implementação simplificada
        base_accuracy = 0.8
        
        # Ajustar baseado na confiança original
        confidence_bonus = prediction.confidence.value * 0.2
        
        return min(1.0, base_accuracy + confidence_bonus)
    
    def _update_accuracy_metrics(self):
        """Atualiza métricas de precisão geral"""
        
        if self.total_predictions > 0:
            self.overall_accuracy = self.correct_predictions / self.total_predictions
    
    def _update_enemy_action_history(self, context: Dict[str, Any]):
        """Atualiza histórico de ações inimigas"""
        
        recent_actions = context.get('recent_enemy_actions', [])
        
        for action_data in recent_actions:
            enemy_action = EnemyAction(
                timestamp=action_data.get('timestamp', time.time()),
                action_type=action_data.get('action_type', 'unknown'),
                card=action_data.get('card'),
                position=action_data.get('position'),
                elixir_cost=action_data.get('elixir_cost', 0),
                context=action_data.get('context', {})
            )
            
            self.enemy_action_history.append(enemy_action)
    
    def _update_enemy_profile(self, new_patterns: List[BehaviorPattern]):
        """Atualiza perfil do inimigo com novos padrões"""
        
        if not self.current_enemy_profile:
            return
        
        # Adicionar novos padrões
        for pattern in new_patterns:
            self.current_enemy_profile.behavior_patterns[pattern.pattern_id] = pattern
        
        # Atualizar preferências de cartas
        recent_cards = [action.card for action in list(self.enemy_action_history)[-20:] 
                       if action.card]
        
        card_counts = defaultdict(int)
        for card in recent_cards:
            card_counts[card] += 1
        
        total_cards = len(recent_cards)
        if total_cards > 0:
            for card, count in card_counts.items():
                self.current_enemy_profile.card_preferences[card] = count / total_cards
        
        # Atualizar heatmap de posições
        recent_positions = [(action.position, action.card) for action in list(self.enemy_action_history)[-30:] 
                          if action.position and action.card]
        
        for position, card in recent_positions:
            x, y = int(position[0]), int(position[1])
            if 0 <= x < 18 and 0 <= y < 32:
                # Incrementar heatmap com decaimento
                current_value = self.current_enemy_profile.position_heatmap[y, x]
                self.current_enemy_profile.position_heatmap[y, x] = min(1.0, current_value + 0.1)
        
        # Aplicar decaimento temporal ao heatmap
        self.current_enemy_profile.position_heatmap *= 0.99
        
        # Atualizar estatísticas
        self.current_enemy_profile.total_actions = len(self.enemy_action_history)
        self.current_enemy_profile.prediction_accuracy = self.overall_accuracy
    
    def _assess_current_threats(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Avalia ameaças atuais baseadas nas predições"""
        
        threat_assessment = {
            'immediate_threats': [],
            'potential_threats': [],
            'threat_level': ThreatLevel.LOW,
            'recommended_actions': []
        }
        
        for prediction in self.active_predictions:
            if prediction.threat_level.value >= 0.7:
                threat_assessment['immediate_threats'].append({
                    'prediction_id': prediction.prediction_id,
                    'predicted_card': prediction.predicted_card.name if prediction.predicted_card else None,
                    'predicted_position': prediction.predicted_position,
                    'timing': prediction.predicted_timing,
                    'confidence': prediction.confidence.value
                })
            
            elif prediction.threat_level.value >= 0.4:
                threat_assessment['potential_threats'].append({
                    'prediction_id': prediction.prediction_id,
                    'predicted_card': prediction.predicted_card.name if prediction.predicted_card else None,
                    'timing': prediction.predicted_timing
                })
        
        # Determinar nível geral de ameaça
        if threat_assessment['immediate_threats']:
            threat_assessment['threat_level'] = ThreatLevel.HIGH
        elif threat_assessment['potential_threats']:
            threat_assessment['threat_level'] = ThreatLevel.MODERATE
        
        return threat_assessment
    
    def _recommend_preparations(self, predictions: List[MovementPrediction]) -> List[str]:
        """Recomenda preparações baseadas nas predições"""
        
        recommendations = []
        
        for prediction in predictions:
            if prediction.confidence.value >= 0.6:
                if prediction.prediction_type == PredictionType.CARD_PLAY:
                    if prediction.predicted_card:
                        counters = self._get_card_counters(prediction.predicted_card)
                        if counters:
                            recommendations.append(
                                f"Preparar {counters[0].name} para contra {prediction.predicted_card.name}"
                            )
                
                elif prediction.prediction_type == PredictionType.DEFENSIVE_RESPONSE:
                    recommendations.append("Preparar para resposta defensiva inimiga")
                
                elif prediction.prediction_type == PredictionType.COUNTER_ATTACK:
                    recommendations.append("Preparar defesa para contra-ataque iminente")
        
        return recommendations
    
    def _calculate_confidence_metrics(self) -> Dict[str, float]:
        """Calcula métricas de confiança do sistema"""
        
        if not self.active_predictions:
            return {'overall_confidence': 0.0, 'prediction_count': 0}
        
        confidence_values = [p.confidence.value for p in self.active_predictions]
        avg_confidence = sum(confidence_values) / len(confidence_values)
        
        return {
            'overall_confidence': avg_confidence,
            'prediction_count': len(self.active_predictions),
            'high_confidence_predictions': len([p for p in self.active_predictions if p.confidence.value >= 0.7]),
            'historical_accuracy': self.overall_accuracy
        }
    
    # Métodos auxiliares
    
    def _convert_to_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """Converte valor numérico para enum de confiança"""
        
        if confidence >= 0.8:
            return ConfidenceLevel.VERY_HIGH
        elif confidence >= 0.6:
            return ConfidenceLevel.HIGH
        elif confidence >= 0.4:
            return ConfidenceLevel.MEDIUM
        elif confidence >= 0.2:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.VERY_LOW
    
    def _assess_card_threat(self, card: Cards, context: Dict[str, Any]) -> ThreatLevel:
        """Avalia nível de ameaça de uma carta"""
        
        # Cartas de alto dano às torres
        high_threat_cards = [Cards.HOG_RIDER, Cards.BALLOON, Cards.GIANT, Cards.GOLEM]
        
        if card in high_threat_cards:
            return ThreatLevel.HIGH
        
        # Cartas de suporte/defesa
        support_cards = [Cards.ARCHERS, Cards.MUSKETEER, Cards.WIZARD]
        
        if card in support_cards:
            return ThreatLevel.MODERATE
        
        return ThreatLevel.LOW
    
    def _get_card_cost(self, card: Cards) -> int:
        """Retorna custo de elixir de uma carta"""
        
        card_costs = {
            Cards.GIANT: 5, Cards.MUSKETEER: 4, Cards.HOG_RIDER: 4,
            Cards.ARCHERS: 3, Cards.CANNON: 3, Cards.MINIPEKKA: 4,
            Cards.MINIONS: 3, Cards.BABY_DRAGON: 4, Cards.BALLOON: 5,
            Cards.FREEZE: 4, Cards.X_BOW: 6, Cards.TESLA: 4,
            Cards.GOLEM: 8, Cards.NIGHT_WITCH: 4, Cards.ICE_SPIRIT: 1,
            Cards.MINER: 3, Cards.WIZARD: 5
        }
        
        return card_costs.get(card, 3)
    
    def _get_card_counters(self, card: Cards) -> List[Cards]:
        """Retorna cartas que contram a carta especificada"""
        
        counters = {
                    Cards.GIANT: [Cards.MINIPEKKA, Cards.CANNON, Cards.INFERNO_TOWER],
        Cards.HOG_RIDER: [Cards.CANNON, Cards.TESLA, Cards.MINIPEKKA],
            Cards.BALLOON: [Cards.MUSKETEER, Cards.ARCHERS, Cards.TESLA],
            Cards.MINIONS: [Cards.ARCHERS, Cards.WIZARD, Cards.ARROWS],
            Cards.BABY_DRAGON: [Cards.MUSKETEER, Cards.ARCHERS],
            Cards.GOLEM: [Cards.INFERNO_TOWER, Cards.MINIPEKKA]
        }
        
        return counters.get(card, [])
    
    def _is_defensive_action(self, action: EnemyAction) -> bool:
        """Verifica se uma ação é defensiva"""
        
        defensive_cards = [Cards.CANNON, Cards.TESLA, Cards.ARCHERS, 
                          Cards.MINIPEKKA, Cards.INFERNO_TOWER]
        
        return action.card in defensive_cards
    
    def _matches_sequence_pattern(self, recent_cards: List[Cards], 
                                pattern: BehaviorPattern) -> bool:
        """Verifica se sequência recente corresponde a um padrão"""
        
        if len(recent_cards) < len(pattern.typical_responses):
            return False
        
        # Verificar últimas cartas
        recent_sequence = recent_cards[-len(pattern.typical_responses):]
        
        return recent_sequence == pattern.typical_responses
    
    def _should_predict_defensive_response(self, context: Dict[str, Any]) -> bool:
        """Verifica se deve predizer resposta defensiva"""
        
        our_threats = context.get('our_threats', [])
        return len(our_threats) > 0
    
    def _should_predict_counter_attack(self, context: Dict[str, Any]) -> bool:
        """Verifica se deve predizer contra-ataque"""
        
        enemy_elixir = context.get('enemy_elixir', 5)
        our_elixir = context.get('our_elixir', 5)
        
        return enemy_elixir > our_elixir + 2
    
    def _estimate_card_timing(self, context: Dict[str, Any]) -> float:
        """Estima timing para próxima carta"""
        
        enemy_elixir = context.get('enemy_elixir', 5)
        
        if enemy_elixir >= 8:
            return 1.0  # Ação rápida com muito elixir
        elif enemy_elixir >= 5:
            return 2.0  # Timing normal
        else:
            return 3.0  # Aguardar mais elixir
    
    def _initialize_behavior_database(self) -> Dict[str, Any]:
        """Inicializa base de dados de comportamentos"""
        
        return {
            'common_sequences': [
                [Cards.GIANT, Cards.MUSKETEER, Cards.ARCHERS],
                [Cards.HOG_RIDER, Cards.ICE_SPIRIT],
                [Cards.BALLOON, Cards.FREEZE],
                [Cards.GOLEM, Cards.NIGHT_WITCH, Cards.BABY_DRAGON]
            ],
            'defensive_responses': {
                Cards.GIANT: [Cards.MINIPEKKA, Cards.CANNON],
                Cards.HOG_RIDER: [Cards.CANNON, Cards.TESLA],
                Cards.BALLOON: [Cards.MUSKETEER, Cards.ARCHERS]
            },
            'timing_patterns': {
                'aggressive': {'avg_interval': 2.0, 'std_dev': 0.5},
                'defensive': {'avg_interval': 3.5, 'std_dev': 1.0},
                'balanced': {'avg_interval': 2.8, 'std_dev': 0.8}
            }
        }
    
    def _initialize_interaction_matrix(self) -> Dict[Tuple[Cards, Cards], float]:
        """Inicializa matriz de interações entre cartas"""
        
        return {
            (Cards.MINIPEKKA, Cards.GIANT): 0.9,
            (Cards.ARCHERS, Cards.MINIONS): 0.8,
            (Cards.CANNON, Cards.HOG_RIDER): 0.9,
            (Cards.MUSKETEER, Cards.BALLOON): 0.8
        }
    
    def _serialize_enemy_profile(self) -> Dict[str, Any]:
        """Serializa perfil do inimigo para comunicação"""
        
        if not self.current_enemy_profile:
            return {}
        
        return {
            'player_id': self.current_enemy_profile.player_id,
            'playstyle': self.current_enemy_profile.playstyle,
            'skill_level': self.current_enemy_profile.skill_level,
            'total_actions': self.current_enemy_profile.total_actions,
            'prediction_accuracy': self.current_enemy_profile.prediction_accuracy,
            'top_card_preferences': dict(sorted(
                self.current_enemy_profile.card_preferences.items(),
                key=lambda x: x[1], reverse=True
            )[:5]),
            'behavior_pattern_count': len(self.current_enemy_profile.behavior_patterns)
        }
    
    def _serialize_prediction(self, prediction: MovementPrediction) -> Dict[str, Any]:
        """Serializa predição para comunicação"""
        
        return {
            'prediction_id': prediction.prediction_id,
            'type': prediction.prediction_type.value,
            'predicted_card': prediction.predicted_card.name if prediction.predicted_card else None,
            'predicted_position': prediction.predicted_position,
            'predicted_timing': prediction.predicted_timing,
            'confidence': prediction.confidence.value,
            'threat_level': prediction.threat_level.value,
            'reasoning': prediction.reasoning
        }
    
    def _communicate_predictions(self, analysis: Dict[str, Any]):
        """Comunica predições com outros neurônios"""
        
        if hasattr(self.brain, 'receive_enemy_predictions'):
            self.brain.receive_enemy_predictions(analysis)
    
    def get_prediction_summary(self) -> Dict[str, Any]:
        """Retorna resumo do sistema de predição"""
        
        return {
            'total_predictions_made': self.total_predictions,
            'correct_predictions': self.correct_predictions,
            'overall_accuracy': self.overall_accuracy,
            'active_predictions': len(self.active_predictions),
            'enemy_profile_available': self.current_enemy_profile is not None,
            'action_history_size': len(self.enemy_action_history),
            'behavior_patterns_identified': len(self.current_enemy_profile.behavior_patterns) if self.current_enemy_profile else 0,
            'prediction_types': list(set(p.prediction_type.value for p in self.active_predictions)),
            'confidence_distribution': {
                'very_high': len([p for p in self.active_predictions if p.confidence == ConfidenceLevel.VERY_HIGH]),
                'high': len([p for p in self.active_predictions if p.confidence == ConfidenceLevel.HIGH]),
                'medium': len([p for p in self.active_predictions if p.confidence == ConfidenceLevel.MEDIUM]),
                'low': len([p for p in self.active_predictions if p.confidence == ConfidenceLevel.LOW])
            }
        }


class PatternRecognitionEngine:
    """Engine auxiliar para reconhecimento de padrões"""
    
    def __init__(self):
        self.pattern_cache = {}
    
    def analyze_patterns(self, data: List[Any]) -> List[Dict[str, Any]]:
        """Analisa padrões nos dados"""
        # Implementação simplificada
        return []


class PredictionAccuracyTracker:
    """Tracker auxiliar para precisão das predições"""
    
    def __init__(self):
        self.accuracy_history = deque(maxlen=100)
    
    def track_prediction(self, prediction: MovementPrediction, was_correct: bool):
        """Registra resultado de uma predição"""
        self.accuracy_history.append({
            'prediction_type': prediction.prediction_type.value,
            'confidence': prediction.confidence.value,
            'was_correct': was_correct,
            'timestamp': time.time()
        })
    
    def get_accuracy_by_type(self, prediction_type: str) -> float:
        """Retorna precisão por tipo de predição"""
        type_predictions = [p for p in self.accuracy_history if p['prediction_type'] == prediction_type]
        
        if not type_predictions:
            return 0.0
        
        correct_count = sum(1 for p in type_predictions if p['was_correct'])
        return correct_count / len(type_predictions)

