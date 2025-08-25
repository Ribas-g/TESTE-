"""
Sistema de Aprendizado de Padrões - Neurônio de Memória de Longo Prazo
====================================================================

Este sistema funciona como a memória de longo prazo do cérebro do bot,
aprendendo com sucessos e falhas para melhorar decisões futuras.
"""

from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from enum import Enum
import time
import json
import math
import statistics
from collections import defaultdict, deque

from clashroyalebuildabot import Cards


class ActionResult(Enum):
    """Resultado de uma ação"""
    SUCCESS = "success"           # Ação bem-sucedida
    FAILURE = "failure"           # Ação falhou
    PARTIAL = "partial"           # Sucesso parcial
    UNKNOWN = "unknown"           # Resultado ainda não conhecido


class ContextType(Enum):
    """Tipos de contexto para aprendizado"""
    ELIXIR_ADVANTAGE = "elixir_advantage"     # Vantagem de elixir
    ELIXIR_DISADVANTAGE = "elixir_disadvantage"
    EARLY_GAME = "early_game"                 # Fase do jogo
    MID_GAME = "mid_game"
    LATE_GAME = "late_game"
    OVERTIME = "overtime"
    UNDER_PRESSURE = "under_pressure"        # Situação tática
    COUNTER_ATTACK = "counter_attack"
    DEFENSIVE = "defensive"
    OFFENSIVE = "offensive"
    ENEMY_LOW_ELIXIR = "enemy_low_elixir"    # Estado do oponente
    ENEMY_HIGH_ELIXIR = "enemy_high_elixir"


@dataclass
class GameContext:
    """Contexto do jogo no momento de uma ação"""
    our_elixir: int
    enemy_elixir: int
    game_time: float
    our_tower_hp: Dict[str, int]
    enemy_tower_hp: Dict[str, int]
    units_on_field: List[str]  # IDs das unidades
    recent_enemy_plays: List[str]  # Últimas cartas jogadas pelo inimigo
    phase: str
    pressure_level: float  # 0.0 a 1.0
    
    def get_context_tags(self) -> Set[ContextType]:
        """Extrai tags de contexto para categorização"""
        tags = set()
        
        # Vantagem de elixir
        elixir_diff = self.our_elixir - self.enemy_elixir
        if elixir_diff >= 2:
            tags.add(ContextType.ELIXIR_ADVANTAGE)
        elif elixir_diff <= -2:
            tags.add(ContextType.ELIXIR_DISADVANTAGE)
        
        # Fase do jogo
        if self.game_time < 60:
            tags.add(ContextType.EARLY_GAME)
        elif self.game_time < 180:
            tags.add(ContextType.MID_GAME)
        elif self.game_time < 300:
            tags.add(ContextType.LATE_GAME)
        else:
            tags.add(ContextType.OVERTIME)
        
        # Situação tática
        if self.pressure_level > 0.7:
            tags.add(ContextType.UNDER_PRESSURE)
        elif self.pressure_level < 0.3:
            tags.add(ContextType.COUNTER_ATTACK)
        
        # Estado do oponente
        if self.enemy_elixir <= 2:
            tags.add(ContextType.ENEMY_LOW_ELIXIR)
        elif self.enemy_elixir >= 8:
            tags.add(ContextType.ENEMY_HIGH_ELIXIR)
        
        return tags


@dataclass
class ActionRecord:
    """Registro de uma ação executada"""
    timestamp: float
    action_type: str  # "play_card", "wait", "combo", etc.
    card: Optional[Cards]
    position: Optional[Tuple[float, float]]
    context: GameContext
    context_tags: Set[ContextType]
    
    # Resultado da ação
    result: ActionResult = ActionResult.UNKNOWN
    damage_dealt: int = 0
    damage_received: int = 0
    elixir_efficiency: float = 0.0  # Dano por elixir
    tower_damage: int = 0
    units_killed: int = 0
    units_lost: int = 0
    
    # Métricas temporais
    action_duration: float = 0.0  # Quanto tempo a ação "durou"
    time_to_impact: float = 0.0   # Tempo até ver resultado
    
    # Análise posterior
    was_optimal: Optional[bool] = None
    alternative_actions: List[str] = field(default_factory=list)
    confidence_score: float = 0.0


@dataclass
class PatternTemplate:
    """Template de padrão aprendido"""
    pattern_id: str
    pattern_type: str  # "combo", "counter", "timing", "positioning"
    
    # Condições para aplicar o padrão
    required_cards: List[Cards]
    required_contexts: Set[ContextType]
    enemy_cards_present: List[Cards] = field(default_factory=list)
    enemy_cards_absent: List[Cards] = field(default_factory=list)
    
    # Ações do padrão
    action_sequence: List[Dict[str, Any]] = field(default_factory=list)
    
    # Estatísticas de performance
    success_rate: float = 0.0
    total_uses: int = 0
    successful_uses: int = 0
    average_value: float = 0.0  # Valor médio obtido
    
    # Contextos onde funciona melhor
    best_contexts: Dict[ContextType, float] = field(default_factory=dict)
    worst_contexts: Dict[ContextType, float] = field(default_factory=dict)
    
    # Metadados
    created_at: float = field(default_factory=time.time)
    last_used: float = 0.0
    confidence: float = 0.0


class PatternLearningNeuron:
    """Sistema principal de aprendizado de padrões - Neurônio de Memória de Longo Prazo"""
    
    def __init__(self, brain_interface):
        # Interface com o cérebro principal
        self.brain = brain_interface
        
        # Histórico de ações
        self.action_history: deque = deque(maxlen=1000)  # Últimas 1000 ações
        
        # Padrões aprendidos
        self.learned_patterns: Dict[str, PatternTemplate] = {}
        
        # Análise de performance por carta
        self.card_performance: Dict[Cards, Dict[str, Any]] = defaultdict(lambda: {
            'total_uses': 0,
            'successful_uses': 0,
            'success_rate': 0.0,
            'average_damage': 0.0,
            'average_elixir_efficiency': 0.0,
            'best_contexts': {},
            'worst_contexts': {},
            'best_positions': [],
            'worst_positions': [],
            'best_timings': [],
            'counter_effectiveness': {}  # Contra quais cartas funciona melhor
        })
        
        # Análise de combos
        self.combo_analysis: Dict[Tuple[Cards, ...], Dict[str, Any]] = defaultdict(lambda: {
            'success_rate': 0.0,
            'total_attempts': 0,
            'successful_attempts': 0,
            'average_value': 0.0,
            'best_timing_gaps': [],
            'best_contexts': set(),
            'synergy_score': 0.0
        })
        
        # Análise de contadores
        self.counter_analysis: Dict[Tuple[Cards, Cards], Dict[str, Any]] = defaultdict(lambda: {
            'effectiveness': 0.0,
            'total_encounters': 0,
            'successful_counters': 0,
            'average_elixir_trade': 0.0,
            'best_positions': [],
            'timing_windows': []
        })
        
        # Análise contextual
        self.context_performance: Dict[ContextType, Dict[str, Any]] = defaultdict(lambda: {
            'total_actions': 0,
            'successful_actions': 0,
            'success_rate': 0.0,
            'best_cards': [],
            'worst_cards': [],
            'optimal_strategies': []
        })
        
        # Sistema de recompensas
        self.reward_system = {
            'tower_damage': 10.0,      # Pontos por dano à torre
            'unit_kill': 5.0,          # Pontos por unidade morta
            'elixir_efficiency': 2.0,  # Pontos por eficiência de elixir
            'defensive_stop': 8.0,     # Pontos por parar ataque inimigo
            'combo_bonus': 15.0,       # Bônus por combo bem-sucedido
            'timing_bonus': 5.0,       # Bônus por timing perfeito
            'position_bonus': 3.0      # Bônus por posicionamento ótimo
        }
        
        # Cache de recomendações
        self.recommendation_cache: Dict[str, Any] = {}
        self.cache_timestamp = 0.0
        
        # Configurações de aprendizado
        self.learning_rate = 0.1
        self.pattern_confidence_threshold = 0.7
        self.min_pattern_samples = 5
        self.max_patterns = 100
        
    def record_action(self, action_type: str, card: Optional[Cards], 
                     position: Optional[Tuple[float, float]], context: GameContext) -> str:
        """
        Registra uma ação executada para aprendizado futuro
        
        Returns:
            ID da ação para referência futura
        """
        
        action_id = f"action_{len(self.action_history)}_{time.time()}"
        
        action_record = ActionRecord(
            timestamp=time.time(),
            action_type=action_type,
            card=card,
            position=position,
            context=context,
            context_tags=context.get_context_tags()
        )
        
        self.action_history.append(action_record)
        
        # Comunicar com outros neurônios
        self._communicate_action_to_brain(action_record)
        
        return action_id
    
    def update_action_result(self, action_id: str, result: ActionResult, 
                           metrics: Dict[str, Any]):
        """Atualiza o resultado de uma ação após observar os efeitos"""
        
        # Encontrar a ação no histórico
        action_record = None
        for record in reversed(self.action_history):
            if f"action_{self.action_history.index(record)}_{record.timestamp:.0f}" == action_id:
                action_record = record
                break
        
        if not action_record:
            return
        
        # Atualizar resultado
        action_record.result = result
        action_record.damage_dealt = metrics.get('damage_dealt', 0)
        action_record.damage_received = metrics.get('damage_received', 0)
        action_record.tower_damage = metrics.get('tower_damage', 0)
        action_record.units_killed = metrics.get('units_killed', 0)
        action_record.units_lost = metrics.get('units_lost', 0)
        action_record.action_duration = metrics.get('duration', 0.0)
        action_record.time_to_impact = time.time() - action_record.timestamp
        
        # Calcular eficiência de elixir
        if action_record.card:
            card_cost = self._get_card_cost(action_record.card)
            if card_cost > 0:
                action_record.elixir_efficiency = action_record.damage_dealt / card_cost
        
        # Calcular score de confiança
        action_record.confidence_score = self._calculate_action_confidence(action_record)
        
        # Atualizar análises
        self._update_card_performance(action_record)
        self._update_context_performance(action_record)
        self._analyze_combos()
        self._analyze_counters()
        
        # Aprender novos padrões
        self._learn_patterns()
        
        # Comunicar aprendizado com o cérebro
        self._communicate_learning_to_brain(action_record)
    
    def _calculate_action_confidence(self, action: ActionRecord) -> float:
        """Calcula score de confiança para uma ação"""
        
        confidence = 0.0
        
        # Baseado no resultado
        if action.result == ActionResult.SUCCESS:
            confidence += 0.4
        elif action.result == ActionResult.PARTIAL:
            confidence += 0.2
        elif action.result == ActionResult.FAILURE:
            confidence -= 0.2
        
        # Baseado na eficiência de elixir
        if action.elixir_efficiency > 2.0:  # Muito eficiente
            confidence += 0.3
        elif action.elixir_efficiency > 1.0:  # Eficiente
            confidence += 0.1
        elif action.elixir_efficiency < 0.5:  # Ineficiente
            confidence -= 0.2
        
        # Baseado no dano à torre
        if action.tower_damage > 500:
            confidence += 0.2
        elif action.tower_damage > 200:
            confidence += 0.1
        
        # Baseado no timing
        if action.time_to_impact < 2.0:  # Impacto rápido
            confidence += 0.1
        
        return max(0.0, min(1.0, confidence))
    
    def _update_card_performance(self, action: ActionRecord):
        """Atualiza análise de performance de uma carta"""
        
        if not action.card:
            return
        
        card_stats = self.card_performance[action.card]
        card_stats['total_uses'] += 1
        
        if action.result == ActionResult.SUCCESS:
            card_stats['successful_uses'] += 1
        
        # Atualizar taxa de sucesso
        card_stats['success_rate'] = card_stats['successful_uses'] / card_stats['total_uses']
        
        # Atualizar médias
        card_stats['average_damage'] = self._update_running_average(
            card_stats['average_damage'], 
            action.damage_dealt, 
            card_stats['total_uses']
        )
        
        card_stats['average_elixir_efficiency'] = self._update_running_average(
            card_stats['average_elixir_efficiency'], 
            action.elixir_efficiency, 
            card_stats['total_uses']
        )
        
        # Analisar contextos
        for context_tag in action.context_tags:
            if context_tag not in card_stats['best_contexts']:
                card_stats['best_contexts'][context_tag] = []
            
            card_stats['best_contexts'][context_tag].append(action.confidence_score)
            
            # Manter apenas últimas 20 amostras por contexto
            if len(card_stats['best_contexts'][context_tag]) > 20:
                card_stats['best_contexts'][context_tag] = card_stats['best_contexts'][context_tag][-20:]
        
        # Analisar posições
        if action.position and action.confidence_score > 0.6:
            card_stats['best_positions'].append({
                'position': action.position,
                'confidence': action.confidence_score,
                'context': list(action.context_tags)
            })
            
            # Manter apenas melhores 10 posições
            card_stats['best_positions'].sort(key=lambda x: x['confidence'], reverse=True)
            card_stats['best_positions'] = card_stats['best_positions'][:10]
    
    def _update_context_performance(self, action: ActionRecord):
        """Atualiza análise de performance por contexto"""
        
        for context_tag in action.context_tags:
            context_stats = self.context_performance[context_tag]
            context_stats['total_actions'] += 1
            
            if action.result == ActionResult.SUCCESS:
                context_stats['successful_actions'] += 1
            
            context_stats['success_rate'] = (
                context_stats['successful_actions'] / context_stats['total_actions']
            )
            
            # Atualizar melhores cartas para este contexto
            if action.card and action.confidence_score > 0.6:
                card_entry = {
                    'card': action.card,
                    'confidence': action.confidence_score,
                    'uses': 1
                }
                
                # Procurar carta existente
                found = False
                for entry in context_stats['best_cards']:
                    if entry['card'] == action.card:
                        entry['confidence'] = (entry['confidence'] + action.confidence_score) / 2
                        entry['uses'] += 1
                        found = True
                        break
                
                if not found:
                    context_stats['best_cards'].append(card_entry)
                
                # Ordenar e manter top 5
                context_stats['best_cards'].sort(key=lambda x: x['confidence'], reverse=True)
                context_stats['best_cards'] = context_stats['best_cards'][:5]
    
    def _analyze_combos(self):
        """Analisa combos baseado no histórico de ações"""
        
        # Procurar sequências de cartas jogadas próximas no tempo
        recent_actions = list(self.action_history)[-50:]  # Últimas 50 ações
        
        for i in range(len(recent_actions) - 1):
            action1 = recent_actions[i]
            action2 = recent_actions[i + 1]
            
            if (action1.card and action2.card and 
                action2.timestamp - action1.timestamp < 5.0):  # Combo se < 5 segundos
                
                combo_key = (action1.card, action2.card)
                combo_stats = self.combo_analysis[combo_key]
                
                combo_stats['total_attempts'] += 1
                
                # Avaliar sucesso do combo
                combo_success = (
                    action1.result == ActionResult.SUCCESS and 
                    action2.result == ActionResult.SUCCESS and
                    (action1.confidence_score + action2.confidence_score) / 2 > 0.6
                )
                
                if combo_success:
                    combo_stats['successful_attempts'] += 1
                    
                    # Registrar timing
                    timing_gap = action2.timestamp - action1.timestamp
                    combo_stats['best_timing_gaps'].append(timing_gap)
                    
                    # Manter apenas últimos 10 timings
                    if len(combo_stats['best_timing_gaps']) > 10:
                        combo_stats['best_timing_gaps'] = combo_stats['best_timing_gaps'][-10:]
                    
                    # Registrar contextos bem-sucedidos
                    combo_stats['best_contexts'].update(action1.context_tags)
                    combo_stats['best_contexts'].update(action2.context_tags)
                
                # Atualizar taxa de sucesso
                combo_stats['success_rate'] = (
                    combo_stats['successful_attempts'] / combo_stats['total_attempts']
                )
                
                # Calcular valor médio do combo
                combo_value = (
                    action1.damage_dealt + action2.damage_dealt + 
                    action1.tower_damage + action2.tower_damage
                )
                
                combo_stats['average_value'] = self._update_running_average(
                    combo_stats['average_value'],
                    combo_value,
                    combo_stats['total_attempts']
                )
                
                # Calcular sinergia
                individual_value = (
                    self.card_performance[action1.card]['average_damage'] +
                    self.card_performance[action2.card]['average_damage']
                )
                
                if individual_value > 0:
                    combo_stats['synergy_score'] = combo_value / individual_value
    
    def _analyze_counters(self):
        """Analisa efetividade de contadores baseado no histórico"""
        
        # Procurar situações onde jogamos uma carta logo após o inimigo
        for i, action in enumerate(self.action_history):
            if not action.card or not action.context.recent_enemy_plays:
                continue
            
            # Última carta inimiga
            last_enemy_card = action.context.recent_enemy_plays[-1]
            
            try:
                enemy_card = Cards[last_enemy_card.upper()]
                counter_key = (action.card, enemy_card)
                counter_stats = self.counter_analysis[counter_key]
                
                counter_stats['total_encounters'] += 1
                
                # Avaliar sucesso do counter
                if action.result == ActionResult.SUCCESS and action.confidence_score > 0.6:
                    counter_stats['successful_counters'] += 1
                    
                    # Registrar posição bem-sucedida
                    if action.position:
                        counter_stats['best_positions'].append({
                            'position': action.position,
                            'confidence': action.confidence_score
                        })
                        
                        # Manter apenas melhores 5 posições
                        counter_stats['best_positions'].sort(
                            key=lambda x: x['confidence'], reverse=True
                        )
                        counter_stats['best_positions'] = counter_stats['best_positions'][:5]
                
                # Atualizar efetividade
                counter_stats['effectiveness'] = (
                    counter_stats['successful_counters'] / counter_stats['total_encounters']
                )
                
                # Calcular trade de elixir
                our_cost = self._get_card_cost(action.card)
                enemy_cost = self._get_card_cost(enemy_card)
                elixir_trade = enemy_cost - our_cost + (action.damage_dealt / 100)
                
                counter_stats['average_elixir_trade'] = self._update_running_average(
                    counter_stats['average_elixir_trade'],
                    elixir_trade,
                    counter_stats['total_encounters']
                )
                
            except (KeyError, ValueError):
                continue  # Carta inválida
    
    def _learn_patterns(self):
        """Aprende novos padrões baseado na análise de dados"""
        
        # Aprender padrões de combo
        self._learn_combo_patterns()
        
        # Aprender padrões de counter
        self._learn_counter_patterns()
        
        # Aprender padrões contextuais
        self._learn_contextual_patterns()
        
        # Limpar padrões ineficazes
        self._cleanup_patterns()
    
    def _learn_combo_patterns(self):
        """Aprende padrões de combo eficazes"""
        
        for combo_key, combo_stats in self.combo_analysis.items():
            if (combo_stats['success_rate'] > 0.7 and 
                combo_stats['total_attempts'] >= self.min_pattern_samples):
                
                pattern_id = f"combo_{combo_key[0].name}_{combo_key[1].name}"
                
                if pattern_id not in self.learned_patterns:
                    # Criar novo padrão de combo
                    pattern = PatternTemplate(
                        pattern_id=pattern_id,
                        pattern_type="combo",
                        required_cards=list(combo_key),
                        required_contexts=combo_stats['best_contexts'],
                        success_rate=combo_stats['success_rate'],
                        total_uses=combo_stats['total_attempts'],
                        successful_uses=combo_stats['successful_attempts'],
                        average_value=combo_stats['average_value']
                    )
                    
                    # Definir sequência de ações
                    if combo_stats['best_timing_gaps']:
                        avg_timing = statistics.mean(combo_stats['best_timing_gaps'])
                        pattern.action_sequence = [
                            {
                                'action': 'play_card',
                                'card': combo_key[0],
                                'delay': 0.0
                            },
                            {
                                'action': 'play_card',
                                'card': combo_key[1],
                                'delay': avg_timing
                            }
                        ]
                    
                    pattern.confidence = combo_stats['success_rate']
                    self.learned_patterns[pattern_id] = pattern
                
                else:
                    # Atualizar padrão existente
                    pattern = self.learned_patterns[pattern_id]
                    pattern.success_rate = combo_stats['success_rate']
                    pattern.total_uses = combo_stats['total_attempts']
                    pattern.successful_uses = combo_stats['successful_attempts']
                    pattern.average_value = combo_stats['average_value']
                    pattern.confidence = combo_stats['success_rate']
    
    def _learn_counter_patterns(self):
        """Aprende padrões de counter eficazes"""
        
        for counter_key, counter_stats in self.counter_analysis.items():
            if (counter_stats['effectiveness'] > 0.8 and 
                counter_stats['total_encounters'] >= self.min_pattern_samples):
                
                our_card, enemy_card = counter_key
                pattern_id = f"counter_{our_card.name}_vs_{enemy_card.name}"
                
                if pattern_id not in self.learned_patterns:
                    pattern = PatternTemplate(
                        pattern_id=pattern_id,
                        pattern_type="counter",
                        required_cards=[our_card],
                        enemy_cards_present=[enemy_card],
                        success_rate=counter_stats['effectiveness'],
                        total_uses=counter_stats['total_encounters'],
                        successful_uses=counter_stats['successful_counters']
                    )
                    
                    # Definir melhor posição se disponível
                    if counter_stats['best_positions']:
                        best_pos = counter_stats['best_positions'][0]['position']
                        pattern.action_sequence = [
                            {
                                'action': 'play_card',
                                'card': our_card,
                                'position': best_pos,
                                'delay': 0.0
                            }
                        ]
                    
                    pattern.confidence = counter_stats['effectiveness']
                    self.learned_patterns[pattern_id] = pattern
    
    def _learn_contextual_patterns(self):
        """Aprende padrões baseados em contexto"""
        
        for context_type, context_stats in self.context_performance.items():
            if (context_stats['success_rate'] > 0.75 and 
                context_stats['total_actions'] >= self.min_pattern_samples):
                
                # Criar padrão para melhor carta neste contexto
                if context_stats['best_cards']:
                    best_card_entry = context_stats['best_cards'][0]
                    best_card = best_card_entry['card']
                    
                    pattern_id = f"context_{context_type.value}_{best_card.name}"
                    
                    if pattern_id not in self.learned_patterns:
                        pattern = PatternTemplate(
                            pattern_id=pattern_id,
                            pattern_type="contextual",
                            required_cards=[best_card],
                            required_contexts={context_type},
                            success_rate=best_card_entry['confidence'],
                            confidence=best_card_entry['confidence']
                        )
                        
                        pattern.action_sequence = [
                            {
                                'action': 'play_card',
                                'card': best_card,
                                'delay': 0.0
                            }
                        ]
                        
                        self.learned_patterns[pattern_id] = pattern
    
    def _cleanup_patterns(self):
        """Remove padrões ineficazes ou desatualizados"""
        
        current_time = time.time()
        patterns_to_remove = []
        
        for pattern_id, pattern in self.learned_patterns.items():
            # Remover padrões com baixa confiança
            if pattern.confidence < self.pattern_confidence_threshold:
                patterns_to_remove.append(pattern_id)
            
            # Remover padrões muito antigos não usados
            elif (current_time - pattern.created_at > 3600 and  # 1 hora
                  current_time - pattern.last_used > 1800):     # 30 min sem uso
                patterns_to_remove.append(pattern_id)
        
        for pattern_id in patterns_to_remove:
            del self.learned_patterns[pattern_id]
        
        # Limitar número total de padrões
        if len(self.learned_patterns) > self.max_patterns:
            # Manter apenas os mais confiáveis
            sorted_patterns = sorted(
                self.learned_patterns.items(),
                key=lambda x: x[1].confidence,
                reverse=True
            )
            
            self.learned_patterns = dict(sorted_patterns[:self.max_patterns])
    
    def get_recommendations(self, current_context: GameContext, 
                          available_cards: List[Cards]) -> List[Dict[str, Any]]:
        """
        Retorna recomendações baseadas nos padrões aprendidos
        
        Returns:
            Lista de recomendações ordenadas por confiança
        """
        
        recommendations = []
        context_tags = current_context.get_context_tags()
        
        # Verificar padrões aplicáveis
        for pattern_id, pattern in self.learned_patterns.items():
            if self._pattern_matches_context(pattern, context_tags, available_cards):
                recommendation = {
                    'pattern_id': pattern_id,
                    'pattern_type': pattern.pattern_type,
                    'confidence': pattern.confidence,
                    'success_rate': pattern.success_rate,
                    'actions': pattern.action_sequence,
                    'expected_value': pattern.average_value,
                    'reasoning': self._generate_pattern_reasoning(pattern, context_tags)
                }
                
                recommendations.append(recommendation)
        
        # Adicionar recomendações baseadas em performance de cartas
        for card in available_cards:
            card_stats = self.card_performance[card]
            
            if card_stats['total_uses'] > 0:
                # Calcular confiança baseada no contexto atual
                context_confidence = self._calculate_context_confidence(card, context_tags)
                
                if context_confidence > 0.5:
                    recommendation = {
                        'pattern_id': f"card_performance_{card.name}",
                        'pattern_type': "individual_card",
                        'confidence': context_confidence,
                        'success_rate': card_stats['success_rate'],
                        'actions': [{'action': 'play_card', 'card': card, 'delay': 0.0}],
                        'expected_value': card_stats['average_damage'],
                        'reasoning': [f"Carta {card.name} tem {card_stats['success_rate']:.1%} de sucesso neste contexto"]
                    }
                    
                    recommendations.append(recommendation)
        
        # Ordenar por confiança
        recommendations.sort(key=lambda x: x['confidence'], reverse=True)
        
        return recommendations[:10]  # Top 10 recomendações
    
    def _pattern_matches_context(self, pattern: PatternTemplate, 
                               context_tags: Set[ContextType], 
                               available_cards: List[Cards]) -> bool:
        """Verifica se um padrão se aplica ao contexto atual"""
        
        # Verificar se temos as cartas necessárias
        for required_card in pattern.required_cards:
            if required_card not in available_cards:
                return False
        
        # Verificar contextos necessários
        if pattern.required_contexts:
            if not pattern.required_contexts.intersection(context_tags):
                return False
        
        # TODO: Verificar cartas inimigas presentes/ausentes
        # Isso requer integração com o sistema de detecção de cartas inimigas
        
        return True
    
    def _calculate_context_confidence(self, card: Cards, 
                                    context_tags: Set[ContextType]) -> float:
        """Calcula confiança de uma carta no contexto atual"""
        
        card_stats = self.card_performance[card]
        
        if card_stats['total_uses'] == 0:
            return 0.5  # Confiança neutra para cartas não testadas
        
        base_confidence = card_stats['success_rate']
        
        # Ajustar baseado nos contextos
        context_bonus = 0.0
        context_count = 0
        
        for context_tag in context_tags:
            if context_tag in card_stats['best_contexts']:
                context_scores = card_stats['best_contexts'][context_tag]
                if context_scores:
                    avg_score = statistics.mean(context_scores)
                    context_bonus += avg_score
                    context_count += 1
        
        if context_count > 0:
            context_bonus /= context_count
            # Ponderar contexto com performance base
            final_confidence = (base_confidence * 0.7) + (context_bonus * 0.3)
        else:
            final_confidence = base_confidence
        
        return min(1.0, max(0.0, final_confidence))
    
    def _generate_pattern_reasoning(self, pattern: PatternTemplate, 
                                  context_tags: Set[ContextType]) -> List[str]:
        """Gera explicação textual para uma recomendação de padrão"""
        
        reasoning = []
        
        reasoning.append(f"Padrão {pattern.pattern_type} com {pattern.success_rate:.1%} de sucesso")
        
        if pattern.total_uses > 0:
            reasoning.append(f"Testado {pattern.total_uses} vezes")
        
        if pattern.average_value > 0:
            reasoning.append(f"Valor médio esperado: {pattern.average_value:.0f}")
        
        # Contextos relevantes
        matching_contexts = pattern.required_contexts.intersection(context_tags)
        if matching_contexts:
            context_names = [ctx.value.replace('_', ' ') for ctx in matching_contexts]
            reasoning.append(f"Eficaz em: {', '.join(context_names)}")
        
        return reasoning
    
    def _update_running_average(self, current_avg: float, new_value: float, 
                              count: int) -> float:
        """Atualiza média móvel"""
        if count <= 1:
            return new_value
        return ((current_avg * (count - 1)) + new_value) / count
    
    def _get_card_cost(self, card: Cards) -> int:
        """Retorna custo de elixir de uma carta"""
        # Mapeamento básico - pode ser expandido
        card_costs = {
            Cards.GIANT: 5,
            Cards.MUSKETEER: 4,
            Cards.HOG_RIDER: 4,
            Cards.ARCHERS: 3,
            Cards.CANNON: 3,
            Cards.MINIPEKKA: 4,
            Cards.MINIONS: 3,
            Cards.BABY_DRAGON: 4,
            # Adicionar mais cartas conforme necessário
        }
        return card_costs.get(card, 3)  # Default 3 elixir
    
    def _communicate_action_to_brain(self, action: ActionRecord):
        """Comunica ação registrada para outros neurônios"""
        
        if hasattr(self.brain, 'receive_action_record'):
            self.brain.receive_action_record(action)
    
    def _communicate_learning_to_brain(self, action: ActionRecord):
        """Comunica aprendizado para outros neurônios"""
        
        if hasattr(self.brain, 'receive_learning_update'):
            learning_update = {
                'action': action,
                'new_patterns': len(self.learned_patterns),
                'card_performance': self.card_performance.get(action.card, {}),
                'context_insights': {
                    tag.value: self.context_performance[tag] 
                    for tag in action.context_tags
                }
            }
            self.brain.receive_learning_update(learning_update)
    
    # Interface para outros neurônios
    def receive_temporal_data(self, temporal_data: Dict[str, Any]):
        """Recebe dados do neurônio de tracking temporal"""
        
        # Usar dados temporais para enriquecer análise
        if 'successful_trajectories' in temporal_data:
            for trajectory in temporal_data['successful_trajectories']:
                # Analisar trajetórias bem-sucedidas para aprender padrões de movimento
                pass
        
        if 'failed_trajectories' in temporal_data:
            for trajectory in temporal_data['failed_trajectories']:
                # Analisar falhas para evitar padrões ruins
                pass
    
    def get_learning_summary(self) -> Dict[str, Any]:
        """Retorna resumo do aprendizado para debug e monitoramento"""
        
        return {
            'total_actions_recorded': len(self.action_history),
            'learned_patterns': len(self.learned_patterns),
            'pattern_types': {
                pattern_type: len([p for p in self.learned_patterns.values() 
                                 if p.pattern_type == pattern_type])
                for pattern_type in ['combo', 'counter', 'contextual', 'timing', 'positioning']
            },
            'top_performing_cards': [
                {
                    'card': card.name,
                    'success_rate': stats['success_rate'],
                    'total_uses': stats['total_uses']
                }
                for card, stats in sorted(
                    self.card_performance.items(),
                    key=lambda x: x[1]['success_rate'],
                    reverse=True
                )[:5]
            ],
            'best_combos': [
                {
                    'combo': f"{combo[0].name} + {combo[1].name}",
                    'success_rate': stats['success_rate'],
                    'total_attempts': stats['total_attempts']
                }
                for combo, stats in sorted(
                    self.combo_analysis.items(),
                    key=lambda x: x[1]['success_rate'],
                    reverse=True
                )[:5]
            ],
            'context_performance': {
                context.value: {
                    'success_rate': stats['success_rate'],
                    'total_actions': stats['total_actions']
                }
                for context, stats in self.context_performance.items()
                if stats['total_actions'] > 0
            }
        }

