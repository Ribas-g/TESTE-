"""
Sistema de Simulação de Cenários - Córtex Pré-frontal (Planejamento)
==================================================================

Este sistema funciona como o córtex pré-frontal do cérebro do bot,
simulando cenários futuros antes de tomar decisões.
"""

from typing import Dict, List, Optional, Tuple, Set, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import copy
import random
from collections import defaultdict

from clashroyalebuildabot import Cards


class SimulationOutcome(Enum):
    """Possíveis resultados de uma simulação"""
    VICTORY = "victory"           # Vitória clara
    ADVANTAGE = "advantage"       # Vantagem significativa
    NEUTRAL = "neutral"           # Resultado neutro
    DISADVANTAGE = "disadvantage" # Desvantagem
    DEFEAT = "defeat"            # Derrota clara


class ActionType(Enum):
    """Tipos de ação que podem ser simuladas"""
    PLAY_CARD = "play_card"
    WAIT = "wait"
    COMBO = "combo"
    DEFEND = "defend"
    COUNTER_ATTACK = "counter_attack"


@dataclass
class SimulatedUnit:
    """Representação de uma unidade na simulação"""
    card: Cards
    position: Tuple[float, float]
    hp: int
    max_hp: int
    is_enemy: bool
    speed: float
    damage: int
    range_tiles: float
    target_type: str  # "ground", "air", "both"
    
    # Estado da simulação
    current_target: Optional['SimulatedUnit'] = None
    time_to_target: float = 0.0
    is_attacking: bool = False
    is_moving: bool = True
    
    def distance_to(self, other: 'SimulatedUnit') -> float:
        return math.sqrt(
            (self.position[0] - other.position[0])**2 + 
            (self.position[1] - other.position[1])**2
        )
    
    def can_attack(self, target: 'SimulatedUnit') -> bool:
        """Verifica se pode atacar um alvo"""
        if self.distance_to(target) > self.range_tiles:
            return False
        
        # Verificar tipo de alvo
        if self.target_type == "ground" and target.card in [Cards.MINIONS, Cards.BABY_DRAGON]:
            return False
        elif self.target_type == "air" and target.card not in [Cards.MINIONS, Cards.BABY_DRAGON]:
            return False
        
        return True
    
    def simulate_attack(self, target: 'SimulatedUnit', time_delta: float) -> int:
        """Simula ataque e retorna dano causado"""
        if not self.can_attack(target):
            return 0
        
        # Calcular dano baseado no tempo
        attacks_per_second = 1.0  # Simplificado
        attacks = attacks_per_second * time_delta
        
        damage_dealt = int(self.damage * attacks)
        target.hp = max(0, target.hp - damage_dealt)
        
        return damage_dealt


@dataclass
class SimulatedGameState:
    """Estado do jogo na simulação"""
    our_elixir: int
    enemy_elixir: int
    our_tower_hp: Dict[str, int]
    enemy_tower_hp: Dict[str, int]
    units: List[SimulatedUnit]
    game_time: float
    
    def copy(self) -> 'SimulatedGameState':
        """Cria cópia profunda do estado"""
        return SimulatedGameState(
            our_elixir=self.our_elixir,
            enemy_elixir=self.enemy_elixir,
            our_tower_hp=self.our_tower_hp.copy(),
            enemy_tower_hp=self.enemy_tower_hp.copy(),
            units=[copy.deepcopy(unit) for unit in self.units],
            game_time=self.game_time
        )
    
    def get_our_units(self) -> List[SimulatedUnit]:
        return [unit for unit in self.units if not unit.is_enemy]
    
    def get_enemy_units(self) -> List[SimulatedUnit]:
        return [unit for unit in self.units if unit.is_enemy]


@dataclass
class SimulatedAction:
    """Ação que pode ser simulada"""
    action_type: ActionType
    card: Optional[Cards] = None
    position: Optional[Tuple[float, float]] = None
    delay: float = 0.0
    elixir_cost: int = 0
    
    # Metadados para análise
    reasoning: List[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class SimulationResult:
    """Resultado de uma simulação de cenário"""
    action: SimulatedAction
    outcome: SimulationOutcome
    final_state: SimulatedGameState
    
    # Métricas de avaliação
    score: float = 0.0
    tower_damage_dealt: int = 0
    tower_damage_received: int = 0
    units_killed: int = 0
    units_lost: int = 0
    elixir_efficiency: float = 0.0
    
    # Análise temporal
    simulation_duration: float = 0.0
    time_to_impact: float = 0.0
    
    # Riscos e oportunidades
    risks: List[str] = field(default_factory=list)
    opportunities: List[str] = field(default_factory=list)
    
    # Confiança na simulação
    confidence: float = 0.0
    uncertainty_factors: List[str] = field(default_factory=list)


class ScenarioSimulationNeuron:
    """Sistema principal de simulação de cenários - Córtex Pré-frontal"""
    
    def __init__(self, brain_interface):
        # Interface com o cérebro principal
        self.brain = brain_interface
        
        # Configurações de simulação
        self.simulation_time_horizon = 10.0  # Simular 10 segundos no futuro
        self.simulation_time_step = 0.5      # Passos de 0.5 segundos
        self.max_simulations_per_decision = 5
        self.monte_carlo_iterations = 3      # Iterações para reduzir incerteza
        
        # Base de conhecimento para simulação
        self.card_database = self._initialize_card_database()
        self.interaction_matrix = self._initialize_interaction_matrix()
        
        # Cache de simulações
        self.simulation_cache: Dict[str, SimulationResult] = {}
        self.cache_duration = 2.0  # Cache válido por 2 segundos
        
        # Histórico de precisão das simulações
        self.prediction_accuracy: Dict[str, List[float]] = defaultdict(list)
        
        # Fatores de incerteza
        self.uncertainty_factors = {
            'enemy_card_prediction': 0.2,    # Incerteza sobre próximas cartas inimigas
            'positioning_precision': 0.1,    # Incerteza sobre posicionamento exato
            'timing_precision': 0.15,        # Incerteza sobre timing
            'damage_calculation': 0.1,       # Incerteza nos cálculos de dano
            'ai_behavior': 0.25              # Incerteza sobre comportamento da IA inimiga
        }
    
    def simulate_scenarios(self, current_state: SimulatedGameState, 
                          possible_actions: List[SimulatedAction]) -> List[SimulationResult]:
        """
        Simula múltiplos cenários e retorna resultados ordenados por score
        
        Args:
            current_state: Estado atual do jogo
            possible_actions: Lista de ações possíveis para simular
            
        Returns:
            Lista de resultados ordenados por score (melhor primeiro)
        """
        
        simulation_results = []
        
        for action in possible_actions:
            # Verificar cache primeiro
            cache_key = self._generate_cache_key(current_state, action)
            
            if cache_key in self.simulation_cache:
                cached_result = self.simulation_cache[cache_key]
                if time.time() - cached_result.final_state.game_time < self.cache_duration:
                    simulation_results.append(cached_result)
                    continue
            
            # Executar simulação
            result = self._simulate_single_scenario(current_state, action)
            
            # Armazenar no cache
            self.simulation_cache[cache_key] = result
            simulation_results.append(result)
        
        # Ordenar por score
        simulation_results.sort(key=lambda x: x.score, reverse=True)
        
        # Comunicar resultados com o cérebro
        self._communicate_simulation_results(simulation_results)
        
        return simulation_results
    
    def _simulate_single_scenario(self, initial_state: SimulatedGameState, 
                                 action: SimulatedAction) -> SimulationResult:
        """Simula um único cenário com Monte Carlo para reduzir incerteza"""
        
        monte_carlo_results = []
        
        # Executar múltiplas iterações Monte Carlo
        for iteration in range(self.monte_carlo_iterations):
            result = self._run_simulation_iteration(initial_state, action, iteration)
            monte_carlo_results.append(result)
        
        # Agregar resultados das iterações
        final_result = self._aggregate_monte_carlo_results(monte_carlo_results, action)
        
        return final_result
    
    def _run_simulation_iteration(self, initial_state: SimulatedGameState, 
                                 action: SimulatedAction, iteration: int) -> SimulationResult:
        """Executa uma iteração da simulação"""
        
        # Criar cópia do estado para simulação
        sim_state = initial_state.copy()
        start_time = time.time()
        
        # Aplicar ação inicial
        self._apply_action_to_state(sim_state, action)
        
        # Simular evolução do jogo
        simulation_time = 0.0
        while simulation_time < self.simulation_time_horizon:
            # Avançar simulação
            self._advance_simulation_step(sim_state, self.simulation_time_step)
            
            # Simular possíveis ações inimigas
            self._simulate_enemy_actions(sim_state, simulation_time)
            
            # Verificar condições de parada
            if self._should_stop_simulation(sim_state):
                break
            
            simulation_time += self.simulation_time_step
        
        # Avaliar resultado
        result = self._evaluate_simulation_result(initial_state, sim_state, action)
        result.simulation_duration = time.time() - start_time
        
        # Adicionar fatores de incerteza específicos desta iteração
        self._add_uncertainty_factors(result, iteration)
        
        return result
    
    def _apply_action_to_state(self, state: SimulatedGameState, action: SimulatedAction):
        """Aplica uma ação ao estado da simulação"""
        
        if action.action_type == ActionType.PLAY_CARD and action.card and action.position:
            # Reduzir elixir
            state.our_elixir = max(0, state.our_elixir - action.elixir_cost)
            
            # Criar nova unidade
            new_unit = self._create_simulated_unit(action.card, action.position, False)
            state.units.append(new_unit)
            
        elif action.action_type == ActionType.WAIT:
            # Regenerar elixir
            elixir_regen = min(10, state.our_elixir + 1)
            state.our_elixir = elixir_regen
        
        elif action.action_type == ActionType.COMBO:
            # Aplicar sequência de cartas do combo
            # Implementação específica baseada no tipo de combo
            pass
    
    def _advance_simulation_step(self, state: SimulatedGameState, time_step: float):
        """Avança a simulação por um passo de tempo"""
        
        # Regenerar elixir
        elixir_regen_rate = 1.0  # 1 elixir por segundo (simplificado)
        state.our_elixir = min(10, state.our_elixir + elixir_regen_rate * time_step)
        state.enemy_elixir = min(10, state.enemy_elixir + elixir_regen_rate * time_step)
        
        # Mover unidades
        units_to_remove = []
        for unit in state.units:
            if unit.hp <= 0:
                units_to_remove.append(unit)
                continue
            
            # Encontrar alvo
            if not unit.current_target or unit.current_target.hp <= 0:
                unit.current_target = self._find_target_for_unit(unit, state)
            
            if unit.current_target:
                # Mover em direção ao alvo
                self._move_unit_towards_target(unit, unit.current_target, time_step)
                
                # Atacar se estiver no alcance
                if unit.can_attack(unit.current_target):
                    damage = unit.simulate_attack(unit.current_target, time_step)
                    
                    # Se alvo é torre, aplicar dano
                    if self._is_tower_target(unit.current_target):
                        self._apply_tower_damage(state, unit.current_target, damage)
            else:
                # Mover em direção às torres inimigas
                self._move_unit_towards_towers(unit, state, time_step)
        
        # Remover unidades mortas
        for unit in units_to_remove:
            state.units.remove(unit)
        
        state.game_time += time_step
    
    def _simulate_enemy_actions(self, state: SimulatedGameState, simulation_time: float):
        """Simula possíveis ações do inimigo"""
        
        # Probabilidade de ação inimiga baseada no elixir
        action_probability = min(0.8, state.enemy_elixir / 10.0)
        
        if random.random() < action_probability:
            # Escolher ação inimiga baseada em heurísticas
            enemy_action = self._choose_enemy_action(state)
            
            if enemy_action:
                self._apply_enemy_action(state, enemy_action)
    
    def _choose_enemy_action(self, state: SimulatedGameState) -> Optional[SimulatedAction]:
        """Escolhe uma ação provável para o inimigo"""
        
        our_units = state.get_our_units()
        enemy_units = state.get_enemy_units()
        
        # Se temos muitas unidades atacando, inimigo provavelmente vai defender
        if len(our_units) > len(enemy_units) + 1:
            # Escolher carta defensiva
            defensive_cards = [Cards.CANNON, Cards.ARCHERS, Cards.MINIPEKKA]
            if state.enemy_elixir >= 3:
                card = random.choice(defensive_cards)
                position = self._choose_defensive_position(our_units)
                
                return SimulatedAction(
                    action_type=ActionType.DEFEND,
                    card=card,
                    position=position,
                    elixir_cost=self._get_card_cost(card)
                )
        
        # Se inimigo tem vantagem de elixir, pode atacar
        elif state.enemy_elixir > state.our_elixir + 2:
            offensive_cards = [Cards.HOG_RIDER, Cards.GIANT, Cards.BALLOON]
            if state.enemy_elixir >= 4:
                card = random.choice(offensive_cards)
                position = self._choose_offensive_position()
                
                return SimulatedAction(
                    action_type=ActionType.PLAY_CARD,
                    card=card,
                    position=position,
                    elixir_cost=self._get_card_cost(card)
                )
        
        return None
    
    def _apply_enemy_action(self, state: SimulatedGameState, action: SimulatedAction):
        """Aplica ação inimiga ao estado"""
        
        if action.card and action.position:
            state.enemy_elixir = max(0, state.enemy_elixir - action.elixir_cost)
            
            # Criar unidade inimiga
            enemy_unit = self._create_simulated_unit(action.card, action.position, True)
            state.units.append(enemy_unit)
    
    def _evaluate_simulation_result(self, initial_state: SimulatedGameState, 
                                  final_state: SimulatedGameState, 
                                  action: SimulatedAction) -> SimulationResult:
        """Avalia o resultado de uma simulação"""
        
        result = SimulationResult(
            action=action,
            outcome=SimulationOutcome.NEUTRAL,
            final_state=final_state
        )
        
        # Calcular dano às torres
        result.tower_damage_dealt = self._calculate_tower_damage_dealt(initial_state, final_state)
        result.tower_damage_received = self._calculate_tower_damage_received(initial_state, final_state)
        
        # Calcular unidades mortas/perdidas
        result.units_killed = self._count_enemy_units_killed(initial_state, final_state)
        result.units_lost = self._count_our_units_lost(initial_state, final_state)
        
        # Calcular eficiência de elixir
        if action.elixir_cost > 0:
            value_generated = result.tower_damage_dealt + (result.units_killed * 100)
            result.elixir_efficiency = value_generated / action.elixir_cost
        
        # Calcular score geral
        result.score = self._calculate_simulation_score(result)
        
        # Determinar outcome
        result.outcome = self._determine_outcome(result)
        
        # Identificar riscos e oportunidades
        result.risks = self._identify_risks(final_state)
        result.opportunities = self._identify_opportunities(final_state)
        
        # Calcular confiança
        result.confidence = self._calculate_simulation_confidence(result)
        
        return result
    
    def _calculate_simulation_score(self, result: SimulationResult) -> float:
        """Calcula score geral da simulação"""
        
        score = 0.0
        
        # Dano às torres (muito importante)
        score += result.tower_damage_dealt * 0.01
        score -= result.tower_damage_received * 0.015  # Penalizar mais dano recebido
        
        # Trades de unidades
        score += result.units_killed * 50
        score -= result.units_lost * 60
        
        # Eficiência de elixir
        score += result.elixir_efficiency * 20
        
        # Bônus por outcome
        outcome_bonus = {
            SimulationOutcome.VICTORY: 200,
            SimulationOutcome.ADVANTAGE: 100,
            SimulationOutcome.NEUTRAL: 0,
            SimulationOutcome.DISADVANTAGE: -100,
            SimulationOutcome.DEFEAT: -200
        }
        score += outcome_bonus.get(result.outcome, 0)
        
        # Penalizar alta incerteza
        score -= (1.0 - result.confidence) * 50
        
        return score
    
    def _determine_outcome(self, result: SimulationResult) -> SimulationOutcome:
        """Determina o outcome geral da simulação"""
        
        net_tower_damage = result.tower_damage_dealt - result.tower_damage_received
        net_unit_trade = result.units_killed - result.units_lost
        
        # Vitória clara
        if net_tower_damage > 800 or result.tower_damage_dealt > 1500:
            return SimulationOutcome.VICTORY
        
        # Vantagem
        elif net_tower_damage > 300 or (net_unit_trade > 1 and result.elixir_efficiency > 1.5):
            return SimulationOutcome.ADVANTAGE
        
        # Derrota
        elif net_tower_damage < -500 or result.tower_damage_received > 1000:
            return SimulationOutcome.DEFEAT
        
        # Desvantagem
        elif net_tower_damage < -200 or (net_unit_trade < -1 and result.elixir_efficiency < 0.5):
            return SimulationOutcome.DISADVANTAGE
        
        # Neutro
        else:
            return SimulationOutcome.NEUTRAL
    
    def _aggregate_monte_carlo_results(self, results: List[SimulationResult], 
                                     action: SimulatedAction) -> SimulationResult:
        """Agrega resultados de múltiplas iterações Monte Carlo"""
        
        if not results:
            return SimulationResult(action=action, outcome=SimulationOutcome.NEUTRAL, 
                                  final_state=SimulatedGameState(0, 0, {}, {}, [], 0.0))
        
        # Calcular médias
        avg_score = sum(r.score for r in results) / len(results)
        avg_tower_damage_dealt = sum(r.tower_damage_dealt for r in results) / len(results)
        avg_tower_damage_received = sum(r.tower_damage_received for r in results) / len(results)
        avg_units_killed = sum(r.units_killed for r in results) / len(results)
        avg_units_lost = sum(r.units_lost for r in results) / len(results)
        avg_elixir_efficiency = sum(r.elixir_efficiency for r in results) / len(results)
        avg_confidence = sum(r.confidence for r in results) / len(results)
        
        # Outcome mais comum
        outcome_counts = defaultdict(int)
        for result in results:
            outcome_counts[result.outcome] += 1
        most_common_outcome = max(outcome_counts.items(), key=lambda x: x[1])[0]
        
        # Agregar riscos e oportunidades
        all_risks = []
        all_opportunities = []
        for result in results:
            all_risks.extend(result.risks)
            all_opportunities.extend(result.opportunities)
        
        # Remover duplicatas mantendo ordem
        unique_risks = list(dict.fromkeys(all_risks))
        unique_opportunities = list(dict.fromkeys(all_opportunities))
        
        # Usar estado final da melhor simulação
        best_result = max(results, key=lambda x: x.score)
        
        # Criar resultado agregado
        aggregated_result = SimulationResult(
            action=action,
            outcome=most_common_outcome,
            final_state=best_result.final_state,
            score=avg_score,
            tower_damage_dealt=int(avg_tower_damage_dealt),
            tower_damage_received=int(avg_tower_damage_received),
            units_killed=int(avg_units_killed),
            units_lost=int(avg_units_lost),
            elixir_efficiency=avg_elixir_efficiency,
            risks=unique_risks,
            opportunities=unique_opportunities,
            confidence=avg_confidence
        )
        
        # Calcular variância para medir incerteza
        score_variance = sum((r.score - avg_score)**2 for r in results) / len(results)
        uncertainty_from_variance = min(0.5, score_variance / 1000)  # Normalizar
        
        # Ajustar confiança baseada na variância
        aggregated_result.confidence = max(0.1, avg_confidence - uncertainty_from_variance)
        
        return aggregated_result
    
    def _initialize_card_database(self) -> Dict[Cards, Dict[str, Any]]:
        """Inicializa base de dados das cartas para simulação"""
        
        return {
            Cards.GIANT: {
                'hp': 3275, 'damage': 211, 'speed': 1.0, 'range': 1.0,
                'target_type': 'ground', 'cost': 5, 'type': 'tank'
            },
            Cards.MUSKETEER: {
                'hp': 598, 'damage': 206, 'speed': 1.0, 'range': 6.0,
                'target_type': 'both', 'cost': 4, 'type': 'ranged'
            },
            Cards.HOG_RIDER: {
                'hp': 1408, 'damage': 264, 'speed': 1.6, 'range': 1.0,
                'target_type': 'buildings', 'cost': 4, 'type': 'fast_attacker'
            },
            Cards.ARCHERS: {
                'hp': 252, 'damage': 103, 'speed': 1.0, 'range': 5.0,
                'target_type': 'both', 'cost': 3, 'type': 'ranged'
            },
            Cards.CANNON: {
                'hp': 828, 'damage': 120, 'speed': 0.0, 'range': 5.5,
                'target_type': 'ground', 'cost': 3, 'type': 'building'
            },
            Cards.MINIPEKKA: {
                'hp': 1129, 'damage': 598, 'speed': 1.0, 'range': 1.0,
                'target_type': 'ground', 'cost': 4, 'type': 'mini_tank'
            },
            Cards.MINIONS: {
                'hp': 190, 'damage': 84, 'speed': 1.0, 'range': 2.0,
                'target_type': 'both', 'cost': 3, 'type': 'air_swarm'
            },
            Cards.BABY_DRAGON: {
                'hp': 1200, 'damage': 158, 'speed': 1.0, 'range': 3.5,
                'target_type': 'both', 'cost': 4, 'type': 'air_tank'
            }
        }
    
    def _initialize_interaction_matrix(self) -> Dict[Tuple[Cards, Cards], float]:
        """Inicializa matriz de interações entre cartas"""
        
        # Efetividade de carta A contra carta B (0.0 a 2.0)
        interactions = {}
        
        # Mini PEKKA vs tanques
        interactions[(Cards.MINIPEKKA, Cards.GIANT)] = 1.8
        interactions[(Cards.GIANT, Cards.MINIPEKKA)] = 0.3
        
        # Archers vs air
        interactions[(Cards.ARCHERS, Cards.MINIONS)] = 1.5
        interactions[(Cards.ARCHERS, Cards.BABY_DRAGON)] = 1.2
        
        # Cannon vs ground
        interactions[(Cards.CANNON, Cards.HOG_RIDER)] = 1.6
        interactions[(Cards.CANNON, Cards.GIANT)] = 1.4
        
        # Musketeer versatilidade
        interactions[(Cards.MUSKETEER, Cards.BABY_DRAGON)] = 1.3
        interactions[(Cards.MUSKETEER, Cards.MINIONS)] = 1.4
        
        return interactions
    
    def _create_simulated_unit(self, card: Cards, position: Tuple[float, float], 
                             is_enemy: bool) -> SimulatedUnit:
        """Cria unidade simulada baseada na carta"""
        
        card_data = self.card_database.get(card, {})
        
        return SimulatedUnit(
            card=card,
            position=position,
            hp=card_data.get('hp', 500),
            max_hp=card_data.get('hp', 500),
            is_enemy=is_enemy,
            speed=card_data.get('speed', 1.0),
            damage=card_data.get('damage', 100),
            range_tiles=card_data.get('range', 1.0),
            target_type=card_data.get('target_type', 'ground')
        )
    
    def _find_target_for_unit(self, unit: SimulatedUnit, 
                            state: SimulatedGameState) -> Optional[SimulatedUnit]:
        """Encontra alvo apropriado para uma unidade"""
        
        # Encontrar inimigos no alcance
        potential_targets = []
        
        for other_unit in state.units:
            if other_unit.is_enemy != unit.is_enemy and other_unit.hp > 0:
                if unit.can_attack(other_unit):
                    potential_targets.append(other_unit)
        
        if not potential_targets:
            return None
        
        # Escolher alvo baseado em prioridade
        # Priorizar alvos com menos HP (mais fáceis de matar)
        potential_targets.sort(key=lambda x: x.hp)
        
        return potential_targets[0]
    
    def _move_unit_towards_target(self, unit: SimulatedUnit, target: SimulatedUnit, 
                                time_step: float):
        """Move unidade em direção ao alvo"""
        
        if unit.distance_to(target) <= unit.range_tiles:
            unit.is_moving = False
            unit.is_attacking = True
            return
        
        # Calcular direção
        dx = target.position[0] - unit.position[0]
        dy = target.position[1] - unit.position[1]
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance > 0:
            # Normalizar direção
            dx /= distance
            dy /= distance
            
            # Mover baseado na velocidade
            move_distance = unit.speed * time_step
            
            new_x = unit.position[0] + dx * move_distance
            new_y = unit.position[1] + dy * move_distance
            
            unit.position = (new_x, new_y)
            unit.is_moving = True
            unit.is_attacking = False
    
    def _move_unit_towards_towers(self, unit: SimulatedUnit, state: SimulatedGameState, 
                                time_step: float):
        """Move unidade em direção às torres inimigas"""
        
        # Escolher torre mais próxima
        if unit.is_enemy:
            # Torres nossas (posições aproximadas)
            tower_positions = [(3, 6), (15, 6), (9, 2)]  # Esquerda, direita, rei
        else:
            # Torres inimigas
            tower_positions = [(3, 26), (15, 26), (9, 30)]
        
        closest_tower = min(tower_positions, 
                          key=lambda pos: math.sqrt((unit.position[0] - pos[0])**2 + 
                                                  (unit.position[1] - pos[1])**2))
        
        # Mover em direção à torre
        dx = closest_tower[0] - unit.position[0]
        dy = closest_tower[1] - unit.position[1]
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance > 0:
            dx /= distance
            dy /= distance
            
            move_distance = unit.speed * time_step
            
            new_x = unit.position[0] + dx * move_distance
            new_y = unit.position[1] + dy * move_distance
            
            unit.position = (new_x, new_y)
    
    def _is_tower_target(self, unit: SimulatedUnit) -> bool:
        """Verifica se unidade é uma torre"""
        # Simplificado - em implementação real, verificar posições específicas
        return False
    
    def _apply_tower_damage(self, state: SimulatedGameState, target: SimulatedUnit, damage: int):
        """Aplica dano às torres"""
        # Implementação simplificada
        pass
    
    def _should_stop_simulation(self, state: SimulatedGameState) -> bool:
        """Verifica se simulação deve parar"""
        
        # Parar se uma torre foi destruída
        for hp in state.our_tower_hp.values():
            if hp <= 0:
                return True
        
        for hp in state.enemy_tower_hp.values():
            if hp <= 0:
                return True
        
        # Parar se não há mais unidades
        if not state.units:
            return True
        
        return False
    
    def _calculate_tower_damage_dealt(self, initial: SimulatedGameState, 
                                    final: SimulatedGameState) -> int:
        """Calcula dano causado às torres inimigas"""
        damage = 0
        
        for tower_id in initial.enemy_tower_hp:
            initial_hp = initial.enemy_tower_hp[tower_id]
            final_hp = final.enemy_tower_hp.get(tower_id, 0)
            damage += max(0, initial_hp - final_hp)
        
        return damage
    
    def _calculate_tower_damage_received(self, initial: SimulatedGameState, 
                                       final: SimulatedGameState) -> int:
        """Calcula dano recebido nas nossas torres"""
        damage = 0
        
        for tower_id in initial.our_tower_hp:
            initial_hp = initial.our_tower_hp[tower_id]
            final_hp = final.our_tower_hp.get(tower_id, 0)
            damage += max(0, initial_hp - final_hp)
        
        return damage
    
    def _count_enemy_units_killed(self, initial: SimulatedGameState, 
                                final: SimulatedGameState) -> int:
        """Conta unidades inimigas mortas"""
        initial_enemy_count = len([u for u in initial.units if u.is_enemy])
        final_enemy_count = len([u for u in final.units if u.is_enemy])
        
        return max(0, initial_enemy_count - final_enemy_count)
    
    def _count_our_units_lost(self, initial: SimulatedGameState, 
                            final: SimulatedGameState) -> int:
        """Conta nossas unidades perdidas"""
        initial_our_count = len([u for u in initial.units if not u.is_enemy])
        final_our_count = len([u for u in final.units if not u.is_enemy])
        
        return max(0, initial_our_count - final_our_count)
    
    def _identify_risks(self, state: SimulatedGameState) -> List[str]:
        """Identifica riscos no estado final"""
        risks = []
        
        enemy_units = state.get_enemy_units()
        our_units = state.get_our_units()
        
        # Muitas unidades inimigas
        if len(enemy_units) > len(our_units) + 2:
            risks.append("Inimigo tem vantagem numérica significativa")
        
        # Unidades inimigas próximas às torres
        for unit in enemy_units:
            if unit.position[1] < 10:  # Próximo às nossas torres
                risks.append(f"{unit.card.name} inimigo próximo às torres")
        
        # Baixo elixir
        if state.our_elixir < 3:
            risks.append("Elixir baixo para defesa")
        
        return risks
    
    def _identify_opportunities(self, state: SimulatedGameState) -> List[str]:
        """Identifica oportunidades no estado final"""
        opportunities = []
        
        enemy_units = state.get_enemy_units()
        our_units = state.get_our_units()
        
        # Vantagem numérica
        if len(our_units) > len(enemy_units) + 1:
            opportunities.append("Vantagem numérica para contra-ataque")
        
        # Vantagem de elixir
        if state.our_elixir > state.enemy_elixir + 3:
            opportunities.append("Vantagem de elixir para push")
        
        # Defesas inimigas fracas
        enemy_defensive_units = [u for u in enemy_units if u.position[1] > 20]
        if len(enemy_defensive_units) < 2:
            opportunities.append("Defesa inimiga fraca")
        
        return opportunities
    
    def _calculate_simulation_confidence(self, result: SimulationResult) -> float:
        """Calcula confiança na simulação"""
        
        confidence = 1.0
        
        # Reduzir confiança baseado nos fatores de incerteza
        for factor, uncertainty in self.uncertainty_factors.items():
            confidence -= uncertainty
        
        # Ajustar baseado na duração da simulação
        if result.simulation_duration > self.simulation_time_horizon:
            confidence -= 0.1  # Simulações longas são menos confiáveis
        
        # Ajustar baseado no número de unidades
        unit_count = len(result.final_state.units)
        if unit_count > 10:
            confidence -= 0.1  # Muitas unidades aumentam complexidade
        
        return max(0.1, min(1.0, confidence))
    
    def _add_uncertainty_factors(self, result: SimulationResult, iteration: int):
        """Adiciona fatores de incerteza específicos da iteração"""
        
        uncertainty_factors = []
        
        # Adicionar ruído baseado na iteração
        if iteration > 0:
            uncertainty_factors.append(f"Variação Monte Carlo #{iteration}")
        
        # Incerteza sobre comportamento inimigo
        if len(result.final_state.get_enemy_units()) > 3:
            uncertainty_factors.append("Comportamento inimigo complexo")
        
        # Incerteza sobre timing
        if result.time_to_impact > 5.0:
            uncertainty_factors.append("Impacto de longo prazo")
        
        result.uncertainty_factors = uncertainty_factors
    
    def _generate_cache_key(self, state: SimulatedGameState, action: SimulatedAction) -> str:
        """Gera chave para cache de simulação"""
        
        # Simplificar estado para chave
        state_key = f"{state.our_elixir}_{state.enemy_elixir}_{len(state.units)}"
        action_key = f"{action.action_type.value}_{action.card}_{action.position}"
        
        return f"{state_key}_{action_key}"
    
    def _choose_defensive_position(self, attacking_units: List[SimulatedUnit]) -> Tuple[float, float]:
        """Escolhe posição defensiva baseada nas unidades atacantes"""
        
        if not attacking_units:
            return (9, 16)  # Posição central defensiva
        
        # Calcular centro de massa das unidades atacantes
        avg_x = sum(unit.position[0] for unit in attacking_units) / len(attacking_units)
        avg_y = sum(unit.position[1] for unit in attacking_units) / len(attacking_units)
        
        # Posicionar defesa entre atacantes e torres
        defensive_x = avg_x
        defensive_y = max(12, avg_y - 3)  # Mais próximo das nossas torres
        
        return (defensive_x, defensive_y)
    
    def _choose_offensive_position(self) -> Tuple[float, float]:
        """Escolhe posição ofensiva"""
        
        # Alternar entre lanes
        lanes = [(6, 18), (12, 18)]  # Esquerda e direita
        return random.choice(lanes)
    
    def _get_card_cost(self, card: Cards) -> int:
        """Retorna custo de elixir de uma carta"""
        return self.card_database.get(card, {}).get('cost', 3)
    
    def _communicate_simulation_results(self, results: List[SimulationResult]):
        """Comunica resultados das simulações com outros neurônios"""
        
        if hasattr(self.brain, 'receive_simulation_results'):
            self.brain.receive_simulation_results(results)
        
        # Comunicar com neurônio de aprendizado
        if hasattr(self.brain, 'pattern_learning_neuron'):
            learning_data = {
                'simulation_results': results,
                'prediction_accuracy': self.prediction_accuracy,
                'best_actions': [r.action for r in results[:3]]  # Top 3 ações
            }
            self.brain.pattern_learning_neuron.receive_simulation_data(learning_data)
    
    # Interface para outros neurônios
    def receive_temporal_data(self, temporal_data: Dict[str, Any]):
        """Recebe dados do neurônio de tracking temporal"""
        
        # Usar predições de movimento para melhorar simulações
        if 'movement_predictions' in temporal_data:
            self.movement_predictions = temporal_data['movement_predictions']
        
        # Usar análise de ameaças para priorizar simulações
        if 'threat_analysis' in temporal_data:
            self.current_threats = temporal_data['threat_analysis']
    
    def get_simulation_summary(self) -> Dict[str, Any]:
        """Retorna resumo das simulações para debug e monitoramento"""
        
        return {
            'cached_simulations': len(self.simulation_cache),
            'simulation_config': {
                'time_horizon': self.simulation_time_horizon,
                'time_step': self.simulation_time_step,
                'monte_carlo_iterations': self.monte_carlo_iterations
            },
            'uncertainty_factors': self.uncertainty_factors,
            'prediction_accuracy': {
                factor: (sum(accuracies) / len(accuracies) if accuracies else 0.0)
                for factor, accuracies in self.prediction_accuracy.items()
            },
            'card_database_size': len(self.card_database),
            'interaction_matrix_size': len(self.interaction_matrix)
        }

