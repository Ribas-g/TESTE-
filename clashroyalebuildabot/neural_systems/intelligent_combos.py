"""
Sistema de Combos Inteligentes - Cerebelo (Coordenação Motora)
============================================================

Este sistema funciona como o cerebelo do cérebro do bot,
coordenando sequências complexas de cartas com timing perfeito.
"""

from typing import Dict, List, Optional, Tuple, Set, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import asyncio
from collections import defaultdict, deque

from clashroyalebuildabot import Cards


class ComboType(Enum):
    """Tipos de combo"""
    BEATDOWN = "beatdown"           # Push pesado com tanque
    BRIDGE_SPAM = "bridge_spam"     # Spam rápido na ponte
    SIEGE = "siege"                 # Combos de cerco
    SPELL_BAIT = "spell_bait"       # Isca de feitiços
    CYCLE = "cycle"                 # Combos de ciclo rápido
    COUNTER_PUSH = "counter_push"   # Contra-ataque após defesa
    AIR_ATTACK = "air_attack"       # Ataque aéreo
    SPLIT_PUSH = "split_push"       # Ataque dividido


class ComboPhase(Enum):
    """Fases de execução do combo"""
    PREPARATION = "preparation"     # Preparação (acumular elixir, etc.)
    INITIATION = "initiation"       # Início do combo
    DEVELOPMENT = "development"     # Desenvolvimento do combo
    SUPPORT = "support"             # Adição de suporte
    FINALIZATION = "finalization"   # Finalização do combo
    COMPLETED = "completed"         # Combo completado


class ComboTiming(Enum):
    """Tipos de timing para combos"""
    IMMEDIATE = "immediate"         # Executar imediatamente
    DELAYED = "delayed"             # Aguardar momento específico
    REACTIVE = "reactive"           # Reagir a ação inimiga
    OPPORTUNISTIC = "opportunistic" # Aguardar oportunidade
    SYNCHRONIZED = "synchronized"   # Sincronizar com outras ações


@dataclass
class ComboStep:
    """Passo individual de um combo"""
    step_id: int
    card: Cards
    position: Optional[Tuple[float, float]]
    delay: float  # Delay em segundos desde o passo anterior
    timing_type: ComboTiming
    
    # Condições para executar este passo
    required_elixir: int = 0
    required_conditions: List[str] = field(default_factory=list)
    optional_conditions: List[str] = field(default_factory=list)
    
    # Flexibilidade
    position_flexibility: float = 0.0  # Quão flexível é a posição (0-1)
    timing_flexibility: float = 0.0    # Quão flexível é o timing (0-1)
    
    # Metadados
    importance: float = 1.0  # Importância deste passo (0-1)
    can_skip: bool = False   # Se pode ser pulado se necessário
    alternatives: List[Cards] = field(default_factory=list)  # Cartas alternativas


@dataclass
class ComboTemplate:
    """Template de combo com sequência de passos"""
    combo_id: str
    name: str
    combo_type: ComboType
    description: str
    
    # Sequência de passos
    steps: List[ComboStep] = field(default_factory=list)
    
    # Requisitos
    required_cards: Set[Cards] = field(default_factory=set)
    min_elixir: int = 0
    max_elixir: int = 10
    
    # Condições ideais
    ideal_contexts: Set[str] = field(default_factory=set)
    avoid_contexts: Set[str] = field(default_factory=set)
    
    # Estatísticas
    success_rate: float = 0.0
    average_damage: float = 0.0
    average_elixir_efficiency: float = 0.0
    total_uses: int = 0
    successful_uses: int = 0
    
    # Análise de performance
    best_timing_windows: List[float] = field(default_factory=list)
    worst_enemy_counters: List[Cards] = field(default_factory=list)
    synergy_score: float = 0.0
    
    # Metadados
    difficulty: float = 0.5  # Dificuldade de execução (0-1)
    adaptability: float = 0.5  # Capacidade de adaptação (0-1)
    created_at: float = field(default_factory=time.time)
    last_used: float = 0.0


@dataclass
class ActiveCombo:
    """Combo sendo executado atualmente"""
    template: ComboTemplate
    current_step: int
    start_time: float
    current_phase: ComboPhase
    
    # Estado de execução
    steps_completed: List[int] = field(default_factory=list)
    steps_skipped: List[int] = field(default_factory=list)
    adaptations_made: List[str] = field(default_factory=list)
    
    # Contexto de execução
    initial_elixir: int = 0
    initial_enemy_elixir: int = 0
    execution_context: Dict[str, Any] = field(default_factory=dict)
    
    # Monitoramento
    damage_dealt: int = 0
    elixir_spent: int = 0
    units_deployed: List[str] = field(default_factory=list)
    
    # Timing real
    step_timestamps: List[float] = field(default_factory=list)
    actual_delays: List[float] = field(default_factory=list)


class IntelligentCombosNeuron:
    """Sistema principal de combos inteligentes - Cerebelo"""
    
    def __init__(self, brain_interface):
        # Interface com o cérebro principal
        self.brain = brain_interface
        
        # Templates de combos
        self.combo_templates: Dict[str, ComboTemplate] = {}
        self._initialize_combo_templates()
        
        # Combos ativos
        self.active_combos: List[ActiveCombo] = []
        
        # Histórico de execuções
        self.execution_history: deque = deque(maxlen=100)
        
        # Sistema de aprendizado de timing
        self.timing_patterns: Dict[str, List[float]] = defaultdict(list)
        self.success_patterns: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            'total_attempts': 0,
            'successful_attempts': 0,
            'average_timing': 0.0,
            'best_contexts': [],
            'failure_reasons': []
        })
        
        # Análise de sinergia dinâmica
        self.dynamic_synergies: Dict[Tuple[Cards, Cards], float] = {}
        self.combo_effectiveness: Dict[str, Dict[str, float]] = defaultdict(dict)
        
        # Sistema de adaptação
        self.adaptation_rules: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        
        # Configurações
        self.max_active_combos = 3
        self.timing_precision = 0.2  # Precisão de timing em segundos
        self.adaptation_threshold = 0.3  # Threshold para adaptações
        self.learning_rate = 0.1
        
        # Cache de decisões
        self.combo_cache: Dict[str, List[str]] = {}
        self.cache_timestamp = 0.0
        self.cache_duration = 2.0
    
    def identify_available_combos(self, available_cards: List[Cards], 
                                current_elixir: int, context: Dict[str, Any]) -> List[ComboTemplate]:
        """
        Identifica combos disponíveis baseado nas cartas na mão e contexto
        
        Args:
            available_cards: Cartas disponíveis na mão
            current_elixir: Elixir atual
            context: Contexto do jogo (fase, ameaças, etc.)
            
        Returns:
            Lista de combos disponíveis ordenados por prioridade
        """
        
        available_combos = []
        available_cards_set = set(available_cards)
        
        for combo_id, template in self.combo_templates.items():
            # Verificar se temos as cartas necessárias
            if not template.required_cards.issubset(available_cards_set):
                continue
            
            # Verificar elixir mínimo
            if current_elixir < template.min_elixir:
                continue
            
            # Verificar contexto
            if not self._is_combo_suitable_for_context(template, context):
                continue
            
            # Calcular prioridade do combo
            priority = self._calculate_combo_priority(template, context, current_elixir)
            template_copy = template
            template_copy.priority = priority
            
            available_combos.append(template_copy)
        
        # Ordenar por prioridade
        available_combos.sort(key=lambda x: getattr(x, 'priority', 0), reverse=True)
        
        return available_combos
    
    def execute_combo(self, combo_template: ComboTemplate, 
                     context: Dict[str, Any]) -> ActiveCombo:
        """
        Inicia execução de um combo
        
        Args:
            combo_template: Template do combo a executar
            context: Contexto atual do jogo
            
        Returns:
            Combo ativo sendo executado
        """
        
        # Criar combo ativo
        active_combo = ActiveCombo(
            template=combo_template,
            current_step=0,
            start_time=time.time(),
            current_phase=ComboPhase.PREPARATION,
            initial_elixir=context.get('our_elixir', 0),
            initial_enemy_elixir=context.get('enemy_elixir', 0),
            execution_context=context.copy()
        )
        
        # Adicionar à lista de combos ativos
        self.active_combos.append(active_combo)
        
        # Comunicar início do combo
        self._communicate_combo_start(active_combo)
        
        # Iniciar primeira fase
        self._advance_combo_phase(active_combo, ComboPhase.INITIATION)
        
        return active_combo
    
    def update_active_combos(self, current_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Atualiza todos os combos ativos e retorna ações a executar
        
        Args:
            current_context: Contexto atual do jogo
            
        Returns:
            Lista de ações a executar
        """
        
        actions_to_execute = []
        combos_to_remove = []
        
        for active_combo in self.active_combos:
            # Verificar se combo ainda é válido
            if not self._is_combo_still_valid(active_combo, current_context):
                self._abort_combo(active_combo, "Contexto mudou")
                combos_to_remove.append(active_combo)
                continue
            
            # Processar próximo passo
            action = self._process_combo_step(active_combo, current_context)
            
            if action:
                actions_to_execute.append(action)
            
            # Verificar se combo foi completado
            if active_combo.current_phase == ComboPhase.COMPLETED:
                self._complete_combo(active_combo)
                combos_to_remove.append(active_combo)
        
        # Remover combos finalizados
        for combo in combos_to_remove:
            self.active_combos.remove(combo)
        
        return actions_to_execute
    
    def _process_combo_step(self, active_combo: ActiveCombo, 
                          context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Processa próximo passo de um combo ativo"""
        
        if active_combo.current_step >= len(active_combo.template.steps):
            # Combo completado
            self._advance_combo_phase(active_combo, ComboPhase.COMPLETED)
            return None
        
        current_step = active_combo.template.steps[active_combo.current_step]
        current_time = time.time()
        
        # Verificar se é hora de executar este passo
        if not self._is_step_ready(active_combo, current_step, current_time, context):
            return None
        
        # Verificar condições necessárias
        if not self._check_step_conditions(current_step, context):
            # Tentar adaptação
            adaptation = self._attempt_step_adaptation(active_combo, current_step, context)
            if adaptation:
                active_combo.adaptations_made.append(adaptation['description'])
                current_step = adaptation['adapted_step']
            else:
                # Pular passo se possível
                if current_step.can_skip:
                    active_combo.steps_skipped.append(active_combo.current_step)
                    active_combo.current_step += 1
                    return self._process_combo_step(active_combo, context)
                else:
                    # Abortar combo
                    self._abort_combo(active_combo, f"Não foi possível executar passo {active_combo.current_step}")
                    return None
        
        # Executar passo
        action = self._execute_combo_step(active_combo, current_step, context)
        
        # Registrar execução
        active_combo.steps_completed.append(active_combo.current_step)
        active_combo.step_timestamps.append(current_time)
        
        if len(active_combo.step_timestamps) > 1:
            actual_delay = current_time - active_combo.step_timestamps[-2]
            active_combo.actual_delays.append(actual_delay)
        
        # Avançar para próximo passo
        active_combo.current_step += 1
        
        # Atualizar fase do combo
        self._update_combo_phase(active_combo)
        
        return action
    
    def _execute_combo_step(self, active_combo: ActiveCombo, step: ComboStep, 
                          context: Dict[str, Any]) -> Dict[str, Any]:
        """Executa um passo específico do combo"""
        
        # Calcular posição final (com adaptações se necessário)
        final_position = self._calculate_step_position(step, context)
        
        # Criar ação
        action = {
            'action_type': 'play_card',
            'card': step.card,
            'position': final_position,
            'combo_id': active_combo.template.combo_id,
            'step_id': step.step_id,
            'reasoning': [
                f"Passo {step.step_id} do combo {active_combo.template.name}",
                f"Fase: {active_combo.current_phase.value}"
            ],
            'timing_delay': 0.0,  # Já calculado no timing
            'confidence': self._calculate_step_confidence(step, context)
        }
        
        # Registrar elixir gasto
        elixir_cost = self._get_card_cost(step.card)
        active_combo.elixir_spent += elixir_cost
        active_combo.units_deployed.append(step.card.name)
        
        # Comunicar execução do passo
        self._communicate_step_execution(active_combo, step, action)
        
        return action
    
    def _is_step_ready(self, active_combo: ActiveCombo, step: ComboStep, 
                      current_time: float, context: Dict[str, Any]) -> bool:
        """Verifica se um passo está pronto para ser executado"""
        
        # Verificar delay mínimo
        if active_combo.step_timestamps:
            last_step_time = active_combo.step_timestamps[-1]
            time_since_last = current_time - last_step_time
            
            if time_since_last < step.delay - self.timing_precision:
                return False
        
        # Verificar timing específico
        if step.timing_type == ComboTiming.IMMEDIATE:
            return True
        
        elif step.timing_type == ComboTiming.DELAYED:
            # Aguardar delay específico
            if active_combo.step_timestamps:
                return time_since_last >= step.delay
            else:
                return current_time - active_combo.start_time >= step.delay
        
        elif step.timing_type == ComboTiming.REACTIVE:
            # Aguardar condição específica
            return self._check_reactive_conditions(step, context)
        
        elif step.timing_type == ComboTiming.OPPORTUNISTIC:
            # Aguardar oportunidade ideal
            return self._check_opportunity_window(step, context)
        
        elif step.timing_type == ComboTiming.SYNCHRONIZED:
            # Sincronizar com outras ações
            return self._check_synchronization_conditions(step, context)
        
        return True
    
    def _check_step_conditions(self, step: ComboStep, context: Dict[str, Any]) -> bool:
        """Verifica se condições do passo são atendidas"""
        
        # Verificar elixir
        current_elixir = context.get('our_elixir', 0)
        if current_elixir < step.required_elixir:
            return False
        
        # Verificar condições obrigatórias
        for condition in step.required_conditions:
            if not self._evaluate_condition(condition, context):
                return False
        
        return True
    
    def _attempt_step_adaptation(self, active_combo: ActiveCombo, step: ComboStep, 
                               context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Tenta adaptar um passo que não pode ser executado"""
        
        adaptations = []
        
        # Tentar carta alternativa
        for alt_card in step.alternatives:
            if alt_card in context.get('available_cards', []):
                adapted_step = ComboStep(
                    step_id=step.step_id,
                    card=alt_card,
                    position=step.position,
                    delay=step.delay,
                    timing_type=step.timing_type,
                    required_elixir=self._get_card_cost(alt_card)
                )
                
                if self._check_step_conditions(adapted_step, context):
                    return {
                        'adapted_step': adapted_step,
                        'description': f"Substituiu {step.card.name} por {alt_card.name}"
                    }
        
        # Tentar posição alternativa
        if step.position_flexibility > 0.5:
            alt_positions = self._generate_alternative_positions(step.position, context)
            
            for alt_pos in alt_positions:
                adapted_step = ComboStep(
                    step_id=step.step_id,
                    card=step.card,
                    position=alt_pos,
                    delay=step.delay,
                    timing_type=step.timing_type,
                    required_elixir=step.required_elixir
                )
                
                if self._check_step_conditions(adapted_step, context):
                    return {
                        'adapted_step': adapted_step,
                        'description': f"Mudou posição de {step.position} para {alt_pos}"
                    }
        
        # Tentar timing alternativo
        if step.timing_flexibility > 0.5:
            alt_delays = [step.delay * 0.5, step.delay * 1.5, step.delay + 1.0]
            
            for alt_delay in alt_delays:
                adapted_step = ComboStep(
                    step_id=step.step_id,
                    card=step.card,
                    position=step.position,
                    delay=alt_delay,
                    timing_type=step.timing_type,
                    required_elixir=step.required_elixir
                )
                
                return {
                    'adapted_step': adapted_step,
                    'description': f"Ajustou timing de {step.delay}s para {alt_delay}s"
                }
        
        return None
    
    def _calculate_combo_priority(self, template: ComboTemplate, 
                                context: Dict[str, Any], current_elixir: int) -> float:
        """Calcula prioridade de um combo no contexto atual"""
        
        priority = 0.0
        
        # Base: taxa de sucesso histórica
        priority += template.success_rate * 0.4
        
        # Eficiência de elixir
        if template.average_elixir_efficiency > 0:
            priority += min(0.3, template.average_elixir_efficiency / 3.0)
        
        # Adequação ao contexto
        context_score = self._calculate_context_suitability(template, context)
        priority += context_score * 0.2
        
        # Disponibilidade de elixir
        elixir_ratio = current_elixir / max(1, template.min_elixir)
        priority += min(0.1, elixir_ratio / 2.0)
        
        # Bônus por timing
        if self._is_optimal_timing_for_combo(template, context):
            priority += 0.15
        
        # Penalizar combos muito usados recentemente
        recent_uses = self._count_recent_combo_uses(template.combo_id)
        priority -= min(0.1, recent_uses * 0.02)
        
        return max(0.0, min(1.0, priority))
    
    def _is_combo_suitable_for_context(self, template: ComboTemplate, 
                                     context: Dict[str, Any]) -> bool:
        """Verifica se combo é adequado para o contexto atual"""
        
        # Verificar contextos a evitar
        current_contexts = set(context.get('context_tags', []))
        
        if template.avoid_contexts.intersection(current_contexts):
            return False
        
        # Verificar se tem pelo menos um contexto ideal
        if template.ideal_contexts:
            if not template.ideal_contexts.intersection(current_contexts):
                return False
        
        # Verificar fase do jogo
        game_phase = context.get('game_phase', 'mid_game')
        
        if template.combo_type == ComboType.CYCLE and game_phase == 'late_game':
            return False  # Cycle não é ideal no late game
        
        if template.combo_type == ComboType.BEATDOWN and game_phase == 'early_game':
            return False  # Beatdown precisa de elixir
        
        return True
    
    def _initialize_combo_templates(self):
        """Inicializa templates de combos pré-definidos"""
        
        # Combo Giant + Musketeer (Beatdown clássico)
        giant_musketeer = ComboTemplate(
            combo_id="giant_musketeer",
            name="Giant + Musketeer",
            combo_type=ComboType.BEATDOWN,
            description="Push clássico com tanque e suporte",
            required_cards={Cards.GIANT, Cards.MUSKETEER},
            min_elixir=9,
            ideal_contexts={"elixir_advantage", "mid_game", "late_game"}
        )
        
        giant_musketeer.steps = [
            ComboStep(
                step_id=1,
                card=Cards.GIANT,
                position=(6, 18),
                delay=0.0,
                timing_type=ComboTiming.IMMEDIATE,
                required_elixir=5,
                importance=1.0
            ),
            ComboStep(
                step_id=2,
                card=Cards.MUSKETEER,
                position=(6, 16),
                delay=2.0,
                timing_type=ComboTiming.DELAYED,
                required_elixir=4,
                importance=0.9,
                position_flexibility=0.3
            )
        ]
        
        self.combo_templates["giant_musketeer"] = giant_musketeer
        
        # Combo Hog + Ice Spirit (Cycle rápido)
        hog_ice = ComboTemplate(
            combo_id="hog_ice_spirit",
            name="Hog Rider + Ice Spirit",
            combo_type=ComboType.CYCLE,
            description="Contra-ataque rápido",
            required_cards={Cards.HOG_RIDER, Cards.ICE_SPIRIT},
            min_elixir=5,
            ideal_contexts={"enemy_low_elixir", "counter_attack"}
        )
        
        hog_ice.steps = [
            ComboStep(
                step_id=1,
                card=Cards.HOG_RIDER,
                position=(14.5, 16),
                delay=0.0,
                timing_type=ComboTiming.OPPORTUNISTIC,
                required_elixir=4,
                importance=1.0
            ),
            ComboStep(
                step_id=2,
                card=Cards.ICE_SPIRIT,
                position=(14.5, 17),
                delay=0.5,
                timing_type=ComboTiming.DELAYED,
                required_elixir=1,
                importance=0.7,
                can_skip=True
            )
        ]
        
        self.combo_templates["hog_ice_spirit"] = hog_ice
        
        # Combo Balloon + Freeze (Air Attack)
        balloon_freeze = ComboTemplate(
            combo_id="balloon_freeze",
            name="Balloon + Freeze",
            combo_type=ComboType.AIR_ATTACK,
            description="Ataque aéreo devastador",
            required_cards={Cards.BALLOON, Cards.FREEZE},
            min_elixir=9,
            ideal_contexts={"enemy_weak_air_defense", "late_game"}
        )
        
        balloon_freeze.steps = [
            ComboStep(
                step_id=1,
                card=Cards.BALLOON,
                position=(9, 18),
                delay=0.0,
                timing_type=ComboTiming.OPPORTUNISTIC,
                required_elixir=5,
                importance=1.0
            ),
            ComboStep(
                step_id=2,
                card=Cards.FREEZE,
                position=(9, 24),  # Próximo à torre inimiga
                delay=4.0,
                timing_type=ComboTiming.REACTIVE,
                required_elixir=4,
                importance=1.0,
                required_conditions=["balloon_near_tower"]
            )
        ]
        
        self.combo_templates["balloon_freeze"] = balloon_freeze
        
        # Combo X-Bow + Tesla (Siege)
        xbow_tesla = ComboTemplate(
            combo_id="xbow_tesla",
            name="X-Bow + Tesla",
            combo_type=ComboType.SIEGE,
            description="Setup defensivo de cerco",
            required_cards={Cards.X_BOW, Cards.TESLA},
            min_elixir=10,
            ideal_contexts={"elixir_advantage", "defensive"}
        )
        
        xbow_tesla.steps = [
            ComboStep(
                step_id=1,
                card=Cards.X_BOW,
                position=(9, 16),
                delay=0.0,
                timing_type=ComboTiming.IMMEDIATE,
                required_elixir=6,
                importance=1.0
            ),
            ComboStep(
                step_id=2,
                card=Cards.TESLA,
                position=(9, 14),
                delay=1.0,
                timing_type=ComboTiming.DELAYED,
                required_elixir=4,
                importance=0.8,
                position_flexibility=0.4
            )
        ]
        
        self.combo_templates["xbow_tesla"] = xbow_tesla
        
        # Combo Golem + Night Witch (Beatdown pesado)
        golem_witch = ComboTemplate(
            combo_id="golem_night_witch",
            name="Golem + Night Witch",
            combo_type=ComboType.BEATDOWN,
            description="Push pesado devastador",
            required_cards={Cards.GOLEM, Cards.NIGHT_WITCH},
            min_elixir=12,
            ideal_contexts={"late_game", "elixir_advantage"}
        )
        
        golem_witch.steps = [
            ComboStep(
                step_id=1,
                card=Cards.GOLEM,
                position=(6, 20),
                delay=0.0,
                timing_type=ComboTiming.IMMEDIATE,
                required_elixir=8,
                importance=1.0
            ),
            ComboStep(
                step_id=2,
                card=Cards.NIGHT_WITCH,
                position=(6, 18),
                delay=3.0,
                timing_type=ComboTiming.DELAYED,
                required_elixir=4,
                importance=0.9
            )
        ]
        
        self.combo_templates["golem_night_witch"] = golem_witch
    
    def _advance_combo_phase(self, active_combo: ActiveCombo, new_phase: ComboPhase):
        """Avança combo para nova fase"""
        
        active_combo.current_phase = new_phase
        
        # Comunicar mudança de fase
        if hasattr(self.brain, 'receive_combo_phase_change'):
            self.brain.receive_combo_phase_change({
                'combo_id': active_combo.template.combo_id,
                'old_phase': active_combo.current_phase,
                'new_phase': new_phase,
                'progress': len(active_combo.steps_completed) / len(active_combo.template.steps)
            })
    
    def _update_combo_phase(self, active_combo: ActiveCombo):
        """Atualiza fase do combo baseado no progresso"""
        
        progress = len(active_combo.steps_completed) / len(active_combo.template.steps)
        
        if progress >= 1.0:
            self._advance_combo_phase(active_combo, ComboPhase.COMPLETED)
        elif progress >= 0.8:
            self._advance_combo_phase(active_combo, ComboPhase.FINALIZATION)
        elif progress >= 0.5:
            self._advance_combo_phase(active_combo, ComboPhase.SUPPORT)
        elif progress >= 0.2:
            self._advance_combo_phase(active_combo, ComboPhase.DEVELOPMENT)
    
    def _complete_combo(self, active_combo: ActiveCombo):
        """Finaliza um combo e registra resultados"""
        
        # Calcular métricas finais
        execution_time = time.time() - active_combo.start_time
        success_rate = len(active_combo.steps_completed) / len(active_combo.template.steps)
        
        # Registrar no histórico
        execution_record = {
            'combo_id': active_combo.template.combo_id,
            'execution_time': execution_time,
            'success_rate': success_rate,
            'damage_dealt': active_combo.damage_dealt,
            'elixir_spent': active_combo.elixir_spent,
            'adaptations_made': len(active_combo.adaptations_made),
            'steps_skipped': len(active_combo.steps_skipped),
            'context': active_combo.execution_context,
            'timestamp': time.time()
        }
        
        self.execution_history.append(execution_record)
        
        # Atualizar estatísticas do template
        template = active_combo.template
        template.total_uses += 1
        
        if success_rate > 0.8:  # Considerado sucesso
            template.successful_uses += 1
        
        template.success_rate = template.successful_uses / template.total_uses
        template.last_used = time.time()
        
        # Aprender timing patterns
        self._learn_timing_patterns(active_combo)
        
        # Comunicar conclusão
        self._communicate_combo_completion(active_combo, execution_record)
    
    def _abort_combo(self, active_combo: ActiveCombo, reason: str):
        """Aborta um combo em execução"""
        
        # Registrar aborto
        abort_record = {
            'combo_id': active_combo.template.combo_id,
            'reason': reason,
            'progress': len(active_combo.steps_completed) / len(active_combo.template.steps),
            'time_elapsed': time.time() - active_combo.start_time,
            'context': active_combo.execution_context,
            'timestamp': time.time()
        }
        
        self.execution_history.append(abort_record)
        
        # Comunicar aborto
        if hasattr(self.brain, 'receive_combo_abort'):
            self.brain.receive_combo_abort(abort_record)
    
    def _learn_timing_patterns(self, active_combo: ActiveCombo):
        """Aprende padrões de timing baseado na execução"""
        
        if len(active_combo.actual_delays) < 2:
            return
        
        combo_id = active_combo.template.combo_id
        
        # Registrar delays reais
        for i, delay in enumerate(active_combo.actual_delays):
            pattern_key = f"{combo_id}_step_{i+1}"
            self.timing_patterns[pattern_key].append(delay)
            
            # Manter apenas últimos 20 registros
            if len(self.timing_patterns[pattern_key]) > 20:
                self.timing_patterns[pattern_key] = self.timing_patterns[pattern_key][-20:]
        
        # Atualizar padrões de sucesso
        success_pattern = self.success_patterns[combo_id]
        success_pattern['total_attempts'] += 1
        
        success_rate = len(active_combo.steps_completed) / len(active_combo.template.steps)
        if success_rate > 0.8:
            success_pattern['successful_attempts'] += 1
            
            # Registrar contexto bem-sucedido
            success_pattern['best_contexts'].append(active_combo.execution_context)
            
            # Manter apenas últimos 10 contextos
            if len(success_pattern['best_contexts']) > 10:
                success_pattern['best_contexts'] = success_pattern['best_contexts'][-10:]
    
    def _calculate_step_position(self, step: ComboStep, context: Dict[str, Any]) -> Tuple[float, float]:
        """Calcula posição final para um passo do combo"""
        
        if step.position:
            base_x, base_y = step.position
            
            # Aplicar flexibilidade de posição se necessário
            if step.position_flexibility > 0:
                # Pequenos ajustes baseados no contexto
                adjustment_range = step.position_flexibility * 2.0
                
                # Evitar unidades próximas
                current_units = context.get('current_units', [])
                for unit in current_units:
                    if hasattr(unit, 'position') and unit.position:
                        unit_x, unit_y = unit.position
                        distance = math.sqrt((base_x - unit_x)**2 + (base_y - unit_y)**2)
                        
                        if distance < 2.0:  # Muito próximo
                            # Ajustar posição
                            if base_x < unit_x:
                                base_x -= adjustment_range
                            else:
                                base_x += adjustment_range
            
            return (base_x, base_y)
        
        # Posição padrão se não especificada
        return (9, 16)
    
    def _calculate_step_confidence(self, step: ComboStep, context: Dict[str, Any]) -> float:
        """Calcula confiança na execução de um passo"""
        
        confidence = 0.8  # Base
        
        # Ajustar baseado na importância
        confidence += (step.importance - 0.5) * 0.2
        
        # Ajustar baseado nas condições
        if all(self._evaluate_condition(cond, context) for cond in step.required_conditions):
            confidence += 0.1
        
        # Ajustar baseado no histórico
        # (implementar baseado em dados históricos)
        
        return max(0.1, min(1.0, confidence))
    
    def _check_reactive_conditions(self, step: ComboStep, context: Dict[str, Any]) -> bool:
        """Verifica condições reativas para um passo"""
        
        # Implementar lógica específica baseada nas condições do passo
        for condition in step.required_conditions:
            if condition == "balloon_near_tower":
                # Verificar se balloon está próximo à torre
                current_units = context.get('current_units', [])
                for unit in current_units:
                    if (hasattr(unit, 'card') and unit.card == Cards.BALLOON and
                        hasattr(unit, 'position') and unit.position):
                        # Verificar distância às torres inimigas
                        enemy_towers = [(3, 26), (15, 26), (9, 30)]
                        for tower_x, tower_y in enemy_towers:
                            distance = math.sqrt(
                                (unit.position[0] - tower_x)**2 + 
                                (unit.position[1] - tower_y)**2
                            )
                            if distance < 5.0:  # Próximo à torre
                                return True
                return False
        
        return True
    
    def _check_opportunity_window(self, step: ComboStep, context: Dict[str, Any]) -> bool:
        """Verifica se há janela de oportunidade para o passo"""
        
        # Verificar vantagem de elixir
        our_elixir = context.get('our_elixir', 5)
        enemy_elixir = context.get('enemy_elixir', 5)
        
        if our_elixir - enemy_elixir >= 2:  # Vantagem de elixir
            return True
        
        # Verificar se inimigo tem poucas defesas
        enemy_units = context.get('enemy_units', [])
        defensive_units = [u for u in enemy_units if hasattr(u, 'role') and u.role == 'defense']
        
        if len(defensive_units) < 2:
            return True
        
        return False
    
    def _check_synchronization_conditions(self, step: ComboStep, context: Dict[str, Any]) -> bool:
        """Verifica condições de sincronização"""
        
        # Verificar se outras unidades estão na posição certa
        # (implementar lógica específica de sincronização)
        return True
    
    def _evaluate_condition(self, condition: str, context: Dict[str, Any]) -> bool:
        """Avalia uma condição específica"""
        
        if condition == "elixir_advantage":
            our_elixir = context.get('our_elixir', 5)
            enemy_elixir = context.get('enemy_elixir', 5)
            return our_elixir > enemy_elixir + 1
        
        elif condition == "enemy_low_elixir":
            enemy_elixir = context.get('enemy_elixir', 5)
            return enemy_elixir <= 3
        
        elif condition == "balloon_near_tower":
            return self._check_reactive_conditions(None, context)
        
        # Adicionar mais condições conforme necessário
        return True
    
    def _generate_alternative_positions(self, original_position: Tuple[float, float], 
                                      context: Dict[str, Any]) -> List[Tuple[float, float]]:
        """Gera posições alternativas"""
        
        if not original_position:
            return [(9, 16)]
        
        x, y = original_position
        
        alternatives = [
            (x - 1, y), (x + 1, y),
            (x, y - 1), (x, y + 1),
            (x - 1, y - 1), (x + 1, y + 1)
        ]
        
        # Filtrar posições válidas
        valid_alternatives = []
        for alt_x, alt_y in alternatives:
            if 0 <= alt_x <= 18 and 0 <= alt_y <= 32:
                valid_alternatives.append((alt_x, alt_y))
        
        return valid_alternatives
    
    def _is_combo_still_valid(self, active_combo: ActiveCombo, context: Dict[str, Any]) -> bool:
        """Verifica se combo ainda é válido no contexto atual"""
        
        # Verificar se ainda temos as cartas necessárias
        available_cards = set(context.get('available_cards', []))
        remaining_cards = set()
        
        for i in range(active_combo.current_step, len(active_combo.template.steps)):
            step = active_combo.template.steps[i]
            remaining_cards.add(step.card)
        
        if not remaining_cards.issubset(available_cards):
            return False
        
        # Verificar se contexto ainda é adequado
        if not self._is_combo_suitable_for_context(active_combo.template, context):
            return False
        
        return True
    
    def _calculate_context_suitability(self, template: ComboTemplate, context: Dict[str, Any]) -> float:
        """Calcula adequação do combo ao contexto (0-1)"""
        
        suitability = 0.5  # Base
        
        current_contexts = set(context.get('context_tags', []))
        
        # Bônus por contextos ideais
        ideal_matches = template.ideal_contexts.intersection(current_contexts)
        suitability += len(ideal_matches) * 0.1
        
        # Penalidade por contextos a evitar
        avoid_matches = template.avoid_contexts.intersection(current_contexts)
        suitability -= len(avoid_matches) * 0.2
        
        return max(0.0, min(1.0, suitability))
    
    def _is_optimal_timing_for_combo(self, template: ComboTemplate, context: Dict[str, Any]) -> bool:
        """Verifica se é timing ótimo para o combo"""
        
        # Verificar fase do jogo
        game_phase = context.get('game_phase', 'mid_game')
        
        if template.combo_type == ComboType.BEATDOWN:
            return game_phase in ['mid_game', 'late_game']
        
        elif template.combo_type == ComboType.CYCLE:
            return game_phase in ['early_game', 'mid_game']
        
        elif template.combo_type == ComboType.COUNTER_PUSH:
            return context.get('enemy_elixir', 5) <= 3
        
        return True
    
    def _count_recent_combo_uses(self, combo_id: str) -> int:
        """Conta usos recentes de um combo"""
        
        current_time = time.time()
        recent_threshold = 60.0  # Últimos 60 segundos
        
        count = 0
        for record in self.execution_history:
            if (record.get('combo_id') == combo_id and 
                current_time - record.get('timestamp', 0) < recent_threshold):
                count += 1
        
        return count
    
    def _get_card_cost(self, card: Cards) -> int:
        """Retorna custo de elixir de uma carta"""
        
        card_costs = {
            Cards.GIANT: 5, Cards.MUSKETEER: 4, Cards.HOG_RIDER: 4,
            Cards.ARCHERS: 3, Cards.CANNON: 3, Cards.MINIPEKKA: 4,
            Cards.MINIONS: 3, Cards.BABY_DRAGON: 4, Cards.BALLOON: 5,
            Cards.FREEZE: 4, Cards.X_BOW: 6, Cards.TESLA: 4,
            Cards.GOLEM: 8, Cards.NIGHT_WITCH: 4, Cards.ICE_SPIRIT: 1
        }
        
        return card_costs.get(card, 3)
    
    def _communicate_combo_start(self, active_combo: ActiveCombo):
        """Comunica início de combo com outros neurônios"""
        
        if hasattr(self.brain, 'receive_combo_start'):
            self.brain.receive_combo_start({
                'combo_id': active_combo.template.combo_id,
                'combo_name': active_combo.template.name,
                'combo_type': active_combo.template.combo_type.value,
                'expected_duration': len(active_combo.template.steps) * 2.0,
                'initial_context': active_combo.execution_context
            })
    
    def _communicate_step_execution(self, active_combo: ActiveCombo, step: ComboStep, action: Dict[str, Any]):
        """Comunica execução de passo com outros neurônios"""
        
        if hasattr(self.brain, 'receive_combo_step'):
            self.brain.receive_combo_step({
                'combo_id': active_combo.template.combo_id,
                'step_id': step.step_id,
                'card': step.card.name,
                'position': action['position'],
                'progress': len(active_combo.steps_completed) / len(active_combo.template.steps)
            })
    
    def _communicate_combo_completion(self, active_combo: ActiveCombo, execution_record: Dict[str, Any]):
        """Comunica conclusão de combo com outros neurônios"""
        
        if hasattr(self.brain, 'receive_combo_completion'):
            self.brain.receive_combo_completion(execution_record)
    
    def get_combo_summary(self) -> Dict[str, Any]:
        """Retorna resumo do sistema de combos"""
        
        return {
            'total_combo_templates': len(self.combo_templates),
            'active_combos': len(self.active_combos),
            'execution_history_size': len(self.execution_history),
            'combo_types': list(set(t.combo_type.value for t in self.combo_templates.values())),
            'average_success_rate': sum(t.success_rate for t in self.combo_templates.values()) / max(1, len(self.combo_templates)),
            'most_used_combos': [
                {
                    'combo_id': template.combo_id,
                    'name': template.name,
                    'total_uses': template.total_uses,
                    'success_rate': template.success_rate
                }
                for template in sorted(self.combo_templates.values(), key=lambda x: x.total_uses, reverse=True)[:5]
            ],
            'timing_patterns_learned': len(self.timing_patterns)
        }

