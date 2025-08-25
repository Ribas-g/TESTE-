"""
Sistema de Tracking Temporal - Neurônio de Memória de Curto Prazo
===============================================================

Este sistema funciona como a memória de curto prazo do cérebro do bot,
rastreando cada unidade individualmente e mantendo histórico temporal.
"""

from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import uuid

from clashroyalebuildabot import Cards


class UnitState(Enum):
    """Estados possíveis de uma unidade"""
    SPAWNING = "spawning"           # Aparecendo no campo
    MOVING = "moving"               # Se movendo
    ATTACKING = "attacking"         # Atacando
    DEFENDING = "defending"         # Defendendo
    DYING = "dying"                 # Morrendo
    DEAD = "dead"                   # Morta


class MovementPattern(Enum):
    """Padrões de movimento detectados"""
    STRAIGHT = "straight"           # Movimento reto
    CURVED = "curved"              # Movimento curvo
    ZIGZAG = "zigzag"              # Zigue-zague
    CIRCLING = "circling"          # Circulando
    STOPPED = "stopped"            # Parado
    RETREATING = "retreating"      # Recuando


@dataclass
class Position:
    """Posição no campo com timestamp"""
    x: float
    y: float
    timestamp: float
    
    def distance_to(self, other: 'Position') -> float:
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)


@dataclass
class UnitSnapshot:
    """Snapshot de uma unidade em um momento específico"""
    unit_id: str
    card: Cards
    position: Position
    hp: int
    max_hp: int
    state: UnitState
    target_id: Optional[str]
    is_enemy: bool
    
    # Dados calculados
    speed: float = 0.0
    direction: float = 0.0  # Ângulo em radianos
    hp_percentage: float = field(init=False)
    
    def __post_init__(self):
        self.hp_percentage = self.hp / self.max_hp if self.max_hp > 0 else 0.0


@dataclass
class UnitTrajectory:
    """Trajetória completa de uma unidade"""
    unit_id: str
    card: Cards
    is_enemy: bool
    
    # Histórico temporal
    snapshots: List[UnitSnapshot] = field(default_factory=list)
    
    # Análise de movimento
    movement_pattern: MovementPattern = MovementPattern.STRAIGHT
    average_speed: float = 0.0
    predicted_next_position: Optional[Position] = None
    
    # Análise comportamental
    targets_attacked: List[str] = field(default_factory=list)
    damage_dealt: int = 0
    damage_received: int = 0
    
    # Timestamps importantes
    spawn_time: float = 0.0
    death_time: Optional[float] = None
    last_seen: float = 0.0


class TemporalTracker:
    """Sistema principal de tracking temporal - Neurônio de Memória"""
    
    def __init__(self, brain_interface):
        # Interface com o cérebro principal
        self.brain = brain_interface
        
        # Unidades ativas sendo rastreadas
        self.active_units: Dict[str, UnitTrajectory] = {}
        
        # Histórico de unidades mortas (últimas 50)
        self.dead_units: List[UnitTrajectory] = []
        
        # Sistema de IDs únicos
        self.next_unit_id = 1
        self.unit_id_map: Dict[Tuple[Cards, float, float], str] = {}  # (carta, x, y) -> id
        
        # Análise de padrões temporais
        self.spawn_patterns: Dict[str, List[float]] = {}  # player -> timestamps
        self.movement_analytics: Dict[Cards, Dict[str, float]] = {}
        
        # Cache de predições
        self.position_predictions: Dict[str, Position] = {}
        self.prediction_cache_time = 0.0
        
        # Configurações
        self.max_tracking_distance = 50.0  # Distância máxima para tracking
        self.prediction_horizon = 3.0      # Segundos no futuro para predição
        self.memory_duration = 300.0       # 5 minutos de memória
        
    def update_field_state(self, detected_units: List[Dict]) -> Dict[str, any]:
        """
        Atualiza estado do campo e retorna insights para o cérebro
        
        Args:
            detected_units: Lista de unidades detectadas pelo sistema de visão
            
        Returns:
            Dict com insights temporais para outros neurônios
        """
        current_time = time.time()
        
        # Processar unidades detectadas
        new_snapshots = []
        for unit_data in detected_units:
            snapshot = self._create_snapshot(unit_data, current_time)
            new_snapshots.append(snapshot)
        
        # Atualizar trajetórias existentes ou criar novas
        self._update_trajectories(new_snapshots)
        
        # Limpar unidades antigas
        self._cleanup_old_units(current_time)
        
        # Analisar padrões de movimento
        self._analyze_movement_patterns()
        
        # Gerar predições
        self._generate_position_predictions(current_time)
        
        # Preparar insights para o cérebro
        insights = self._generate_temporal_insights()
        
        # Comunicar com outros neurônios
        self._communicate_with_brain(insights)
        
        return insights
    
    def _create_snapshot(self, unit_data: Dict, timestamp: float) -> UnitSnapshot:
        """Cria snapshot de uma unidade detectada"""
        
        # Determinar ID da unidade
        unit_id = self._get_or_create_unit_id(
            Cards[unit_data['card'].upper()],
            unit_data['x'],
            unit_data['y'],
            timestamp
        )
        
        # Determinar estado da unidade
        state = self._determine_unit_state(unit_data, unit_id)
        
        position = Position(
            x=unit_data['x'],
            y=unit_data['y'],
            timestamp=timestamp
        )
        
        return UnitSnapshot(
            unit_id=unit_id,
            card=Cards[unit_data['card'].upper()],
            position=position,
            hp=unit_data.get('hp', 100),
            max_hp=unit_data.get('max_hp', 100),
            state=state,
            target_id=unit_data.get('target_id'),
            is_enemy=unit_data.get('is_enemy', False)
        )
    
    def _get_or_create_unit_id(self, card: Cards, x: float, y: float, timestamp: float) -> str:
        """Obtém ID existente ou cria novo para uma unidade"""
        
        # Procurar unidade próxima existente
        for unit_id, trajectory in self.active_units.items():
            if trajectory.card == card and trajectory.is_enemy == (x > 9):  # Lado do campo
                last_snapshot = trajectory.snapshots[-1] if trajectory.snapshots else None
                if last_snapshot:
                    distance = math.sqrt(
                        (last_snapshot.position.x - x)**2 + 
                        (last_snapshot.position.y - y)**2
                    )
                    time_diff = timestamp - last_snapshot.position.timestamp
                    
                    # Se está próximo e pouco tempo passou, é a mesma unidade
                    if distance < 3.0 and time_diff < 2.0:
                        return unit_id
        
        # Criar novo ID
        new_id = f"{card.name}_{self.next_unit_id:03d}"
        self.next_unit_id += 1
        return new_id
    
    def _determine_unit_state(self, unit_data: Dict, unit_id: str) -> UnitState:
        """Determina estado atual da unidade"""
        
        # Verificar se é nova unidade
        if unit_id not in self.active_units:
            return UnitState.SPAWNING
        
        trajectory = self.active_units[unit_id]
        if not trajectory.snapshots:
            return UnitState.SPAWNING
        
        last_snapshot = trajectory.snapshots[-1]
        
        # Analisar mudança de HP
        current_hp = unit_data.get('hp', 100)
        if current_hp < last_snapshot.hp:
            return UnitState.DEFENDING if not trajectory.is_enemy else UnitState.ATTACKING
        
        # Analisar movimento
        current_pos = (unit_data['x'], unit_data['y'])
        last_pos = (last_snapshot.position.x, last_snapshot.position.y)
        distance = math.sqrt(
            (current_pos[0] - last_pos[0])**2 + 
            (current_pos[1] - last_pos[1])**2
        )
        
        if distance > 0.5:  # Se moveu significativamente
            return UnitState.MOVING
        else:
            return UnitState.ATTACKING if unit_data.get('target_id') else UnitState.STOPPED
    
    def _update_trajectories(self, snapshots: List[UnitSnapshot]):
        """Atualiza trajetórias com novos snapshots"""
        
        for snapshot in snapshots:
            unit_id = snapshot.unit_id
            
            if unit_id not in self.active_units:
                # Criar nova trajetória
                self.active_units[unit_id] = UnitTrajectory(
                    unit_id=unit_id,
                    card=snapshot.card,
                    is_enemy=snapshot.is_enemy,
                    spawn_time=snapshot.position.timestamp
                )
            
            trajectory = self.active_units[unit_id]
            
            # Calcular velocidade e direção
            if trajectory.snapshots:
                last_snapshot = trajectory.snapshots[-1]
                time_diff = snapshot.position.timestamp - last_snapshot.position.timestamp
                
                if time_diff > 0:
                    distance = snapshot.position.distance_to(last_snapshot.position)
                    snapshot.speed = distance / time_diff
                    
                    # Calcular direção (ângulo)
                    dx = snapshot.position.x - last_snapshot.position.x
                    dy = snapshot.position.y - last_snapshot.position.y
                    snapshot.direction = math.atan2(dy, dx)
            
            # Adicionar snapshot à trajetória
            trajectory.snapshots.append(snapshot)
            trajectory.last_seen = snapshot.position.timestamp
            
            # Manter apenas últimos 50 snapshots por unidade
            if len(trajectory.snapshots) > 50:
                trajectory.snapshots = trajectory.snapshots[-50:]
    
    def _analyze_movement_patterns(self):
        """Analisa padrões de movimento das unidades"""
        
        for unit_id, trajectory in self.active_units.items():
            if len(trajectory.snapshots) < 3:
                continue
            
            # Analisar últimos 5 snapshots
            recent_snapshots = trajectory.snapshots[-5:]
            
            # Calcular velocidade média
            speeds = [s.speed for s in recent_snapshots if s.speed > 0]
            if speeds:
                trajectory.average_speed = sum(speeds) / len(speeds)
            
            # Detectar padrão de movimento
            trajectory.movement_pattern = self._detect_movement_pattern(recent_snapshots)
            
            # Atualizar analytics globais
            card = trajectory.card
            if card not in self.movement_analytics:
                self.movement_analytics[card] = {
                    'avg_speed': 0.0,
                    'common_patterns': {},
                    'survival_time': 0.0
                }
            
            analytics = self.movement_analytics[card]
            
            # Atualizar velocidade média da carta
            if trajectory.average_speed > 0:
                analytics['avg_speed'] = (analytics['avg_speed'] + trajectory.average_speed) / 2
            
            # Contar padrões
            pattern = trajectory.movement_pattern.value
            if pattern not in analytics['common_patterns']:
                analytics['common_patterns'][pattern] = 0
            analytics['common_patterns'][pattern] += 1
    
    def _detect_movement_pattern(self, snapshots: List[UnitSnapshot]) -> MovementPattern:
        """Detecta padrão de movimento baseado em snapshots"""
        
        if len(snapshots) < 3:
            return MovementPattern.STRAIGHT
        
        # Calcular variação de direção
        directions = [s.direction for s in snapshots if s.direction is not None]
        if len(directions) < 2:
            return MovementPattern.STRAIGHT
        
        # Calcular mudanças de direção
        direction_changes = []
        for i in range(1, len(directions)):
            change = abs(directions[i] - directions[i-1])
            # Normalizar para 0-π
            if change > math.pi:
                change = 2 * math.pi - change
            direction_changes.append(change)
        
        if not direction_changes:
            return MovementPattern.STRAIGHT
        
        avg_change = sum(direction_changes) / len(direction_changes)
        max_change = max(direction_changes)
        
        # Classificar padrão
        if avg_change < 0.1:  # Muito pouca mudança
            return MovementPattern.STRAIGHT
        elif max_change > 2.0:  # Mudança drástica
            return MovementPattern.ZIGZAG
        elif avg_change > 0.5:  # Mudança moderada consistente
            return MovementPattern.CURVED
        else:
            return MovementPattern.STRAIGHT
    
    def _generate_position_predictions(self, current_time: float):
        """Gera predições de posição futura para unidades ativas"""
        
        self.position_predictions.clear()
        
        for unit_id, trajectory in self.active_units.items():
            if len(trajectory.snapshots) < 2:
                continue
            
            last_snapshot = trajectory.snapshots[-1]
            
            # Predição baseada em velocidade e direção
            if last_snapshot.speed > 0 and last_snapshot.direction is not None:
                # Calcular posição futura
                future_x = last_snapshot.position.x + (
                    last_snapshot.speed * self.prediction_horizon * 
                    math.cos(last_snapshot.direction)
                )
                future_y = last_snapshot.position.y + (
                    last_snapshot.speed * self.prediction_horizon * 
                    math.sin(last_snapshot.direction)
                )
                
                # Ajustar baseado no padrão de movimento
                if trajectory.movement_pattern == MovementPattern.CURVED:
                    # Adicionar curvatura
                    curve_factor = 0.1
                    future_x += curve_factor * math.sin(last_snapshot.direction)
                    future_y += curve_factor * math.cos(last_snapshot.direction)
                
                predicted_position = Position(
                    x=future_x,
                    y=future_y,
                    timestamp=current_time + self.prediction_horizon
                )
                
                self.position_predictions[unit_id] = predicted_position
                trajectory.predicted_next_position = predicted_position
        
        self.prediction_cache_time = current_time
    
    def _cleanup_old_units(self, current_time: float):
        """Remove unidades antigas da memória"""
        
        units_to_remove = []
        
        for unit_id, trajectory in self.active_units.items():
            # Remover se não foi vista há muito tempo
            if current_time - trajectory.last_seen > 10.0:
                trajectory.death_time = trajectory.last_seen
                self.dead_units.append(trajectory)
                units_to_remove.append(unit_id)
        
        # Remover unidades mortas
        for unit_id in units_to_remove:
            del self.active_units[unit_id]
        
        # Manter apenas últimas 50 unidades mortas
        if len(self.dead_units) > 50:
            self.dead_units = self.dead_units[-50:]
    
    def _generate_temporal_insights(self) -> Dict[str, any]:
        """Gera insights temporais para outros neurônios do cérebro"""
        
        insights = {
            'timestamp': time.time(),
            'active_units': len(self.active_units),
            'unit_positions': {},
            'movement_predictions': {},
            'threat_analysis': {},
            'opportunity_windows': {},
            'spawn_patterns': {},
            'battlefield_state': {}
        }
        
        # Posições atuais
        for unit_id, trajectory in self.active_units.items():
            if trajectory.snapshots:
                last_snapshot = trajectory.snapshots[-1]
                insights['unit_positions'][unit_id] = {
                    'card': trajectory.card.name,
                    'x': last_snapshot.position.x,
                    'y': last_snapshot.position.y,
                    'hp_percentage': last_snapshot.hp_percentage,
                    'state': last_snapshot.state.value,
                    'is_enemy': trajectory.is_enemy,
                    'speed': last_snapshot.speed,
                    'direction': last_snapshot.direction
                }
        
        # Predições de movimento
        for unit_id, predicted_pos in self.position_predictions.items():
            insights['movement_predictions'][unit_id] = {
                'x': predicted_pos.x,
                'y': predicted_pos.y,
                'confidence': 0.8,  # Baseado na qualidade dos dados
                'time_horizon': self.prediction_horizon
            }
        
        # Análise de ameaças
        insights['threat_analysis'] = self._analyze_threats()
        
        # Janelas de oportunidade
        insights['opportunity_windows'] = self._detect_opportunity_windows()
        
        # Padrões de spawn
        insights['spawn_patterns'] = self._analyze_spawn_patterns()
        
        # Estado do campo de batalha
        insights['battlefield_state'] = self._analyze_battlefield_state()
        
        return insights
    
    def _analyze_threats(self) -> Dict[str, any]:
        """Analisa ameaças baseado no tracking temporal"""
        
        threats = {
            'immediate': [],    # Próximos 2 segundos
            'short_term': [],   # 2-5 segundos
            'medium_term': []   # 5-10 segundos
        }
        
        current_time = time.time()
        
        for unit_id, trajectory in self.active_units.items():
            if not trajectory.is_enemy or not trajectory.snapshots:
                continue
            
            last_snapshot = trajectory.snapshots[-1]
            
            # Calcular tempo até ameaça baseado na posição e velocidade
            distance_to_our_towers = min([
                math.sqrt((last_snapshot.position.x - 3)**2 + (last_snapshot.position.y - 6)**2),   # Torre esquerda
                math.sqrt((last_snapshot.position.x - 15)**2 + (last_snapshot.position.y - 6)**2),  # Torre direita
                math.sqrt((last_snapshot.position.x - 9)**2 + (last_snapshot.position.y - 2)**2)    # Torre do rei
            ])
            
            if last_snapshot.speed > 0:
                time_to_threat = distance_to_our_towers / last_snapshot.speed
                
                threat_info = {
                    'unit_id': unit_id,
                    'card': trajectory.card.name,
                    'position': (last_snapshot.position.x, last_snapshot.position.y),
                    'time_to_threat': time_to_threat,
                    'threat_level': self._calculate_threat_level(trajectory),
                    'predicted_path': self.position_predictions.get(unit_id)
                }
                
                if time_to_threat <= 2.0:
                    threats['immediate'].append(threat_info)
                elif time_to_threat <= 5.0:
                    threats['short_term'].append(threat_info)
                elif time_to_threat <= 10.0:
                    threats['medium_term'].append(threat_info)
        
        return threats
    
    def _calculate_threat_level(self, trajectory: UnitTrajectory) -> float:
        """Calcula nível de ameaça de uma unidade (0.0 a 1.0)"""
        
        threat_level = 0.0
        
        # Baseado no tipo de carta
        high_threat_cards = [Cards.PEKKA, Cards.MEGA_KNIGHT, Cards.GOLEM, Cards.GIANT]
        medium_threat_cards = [Cards.HOG_RIDER, Cards.BALLOON, Cards.ROYAL_GIANT]
        
        if trajectory.card in high_threat_cards:
            threat_level += 0.4
        elif trajectory.card in medium_threat_cards:
            threat_level += 0.3
        else:
            threat_level += 0.1
        
        # Baseado na velocidade
        if trajectory.average_speed > 2.0:  # Rápido
            threat_level += 0.2
        elif trajectory.average_speed > 1.0:  # Médio
            threat_level += 0.1
        
        # Baseado no HP
        if trajectory.snapshots:
            last_snapshot = trajectory.snapshots[-1]
            threat_level += last_snapshot.hp_percentage * 0.3
        
        # Baseado na proximidade
        if trajectory.snapshots:
            last_snapshot = trajectory.snapshots[-1]
            if last_snapshot.position.y < 16:  # Passou da ponte
                threat_level += 0.2
        
        return min(1.0, threat_level)
    
    def _detect_opportunity_windows(self) -> Dict[str, any]:
        """Detecta janelas de oportunidade baseado no tracking"""
        
        opportunities = {
            'counter_attack': [],
            'combo_windows': [],
            'defensive_gaps': []
        }
        
        # Detectar oportunidades de contra-ataque
        enemy_units = [t for t in self.active_units.values() if t.is_enemy]
        our_units = [t for t in self.active_units.values() if not t.is_enemy]
        
        # Se inimigo tem poucas unidades defensivas
        enemy_defensive_units = [
            u for u in enemy_units 
            if u.snapshots and u.snapshots[-1].position.y > 20  # Lado defensivo
        ]
        
        if len(enemy_defensive_units) < 2:
            opportunities['counter_attack'].append({
                'type': 'weak_defense',
                'confidence': 0.8,
                'window_duration': 5.0,
                'recommended_cards': ['fast_attackers']
            })
        
        # Detectar janelas de combo
        if len(our_units) >= 1:
            for our_unit in our_units:
                if (our_unit.snapshots and 
                    our_unit.snapshots[-1].state == UnitState.MOVING and
                    our_unit.card in [Cards.GIANT, Cards.GOLEM]):
                    
                    opportunities['combo_windows'].append({
                        'type': 'tank_support',
                        'tank_unit_id': our_unit.unit_id,
                        'confidence': 0.9,
                        'window_duration': 3.0,
                        'recommended_cards': ['support_troops']
                    })
        
        return opportunities
    
    def _analyze_spawn_patterns(self) -> Dict[str, any]:
        """Analisa padrões de spawn do inimigo"""
        
        current_time = time.time()
        patterns = {
            'spawn_frequency': 0.0,
            'preferred_lanes': {'left': 0, 'right': 0, 'center': 0},
            'card_rotation': [],
            'timing_patterns': []
        }
        
        # Analisar spawns recentes (últimos 60 segundos)
        recent_spawns = []
        for trajectory in list(self.active_units.values()) + self.dead_units:
            if (trajectory.is_enemy and 
                current_time - trajectory.spawn_time < 60.0):
                recent_spawns.append(trajectory)
        
        if recent_spawns:
            # Frequência de spawn
            time_span = max(1.0, current_time - min(t.spawn_time for t in recent_spawns))
            patterns['spawn_frequency'] = len(recent_spawns) / time_span
            
            # Lanes preferidas
            for trajectory in recent_spawns:
                if trajectory.snapshots:
                    spawn_x = trajectory.snapshots[0].position.x
                    if spawn_x < 6:
                        patterns['preferred_lanes']['left'] += 1
                    elif spawn_x > 12:
                        patterns['preferred_lanes']['right'] += 1
                    else:
                        patterns['preferred_lanes']['center'] += 1
            
            # Rotação de cartas
            patterns['card_rotation'] = [t.card.name for t in recent_spawns[-8:]]
        
        return patterns
    
    def _analyze_battlefield_state(self) -> Dict[str, any]:
        """Analisa estado geral do campo de batalha"""
        
        state = {
            'unit_density': {'our_side': 0, 'enemy_side': 0},
            'average_unit_health': {'ours': 0.0, 'enemy': 0.0},
            'movement_activity': 0.0,
            'battle_intensity': 0.0
        }
        
        our_units = []
        enemy_units = []
        
        for trajectory in self.active_units.values():
            if trajectory.snapshots:
                last_snapshot = trajectory.snapshots[-1]
                
                if trajectory.is_enemy:
                    enemy_units.append(last_snapshot)
                    if last_snapshot.position.y > 16:  # Lado inimigo
                        state['unit_density']['enemy_side'] += 1
                else:
                    our_units.append(last_snapshot)
                    if last_snapshot.position.y < 16:  # Nosso lado
                        state['unit_density']['our_side'] += 1
        
        # Saúde média
        if our_units:
            state['average_unit_health']['ours'] = sum(u.hp_percentage for u in our_units) / len(our_units)
        
        if enemy_units:
            state['average_unit_health']['enemy'] = sum(u.hp_percentage for u in enemy_units) / len(enemy_units)
        
        # Atividade de movimento
        moving_units = sum(1 for t in self.active_units.values() 
                          if t.snapshots and t.snapshots[-1].state == UnitState.MOVING)
        total_units = len(self.active_units)
        
        if total_units > 0:
            state['movement_activity'] = moving_units / total_units
        
        # Intensidade da batalha
        attacking_units = sum(1 for t in self.active_units.values() 
                             if t.snapshots and t.snapshots[-1].state == UnitState.ATTACKING)
        
        state['battle_intensity'] = attacking_units / max(1, total_units)
        
        return state
    
    def _communicate_with_brain(self, insights: Dict[str, any]):
        """Comunica insights com outros neurônios do cérebro"""
        
        if hasattr(self.brain, 'receive_temporal_insights'):
            self.brain.receive_temporal_insights(insights)
        
        # Comunicação específica com outros neurônios
        if hasattr(self.brain, 'pattern_learning_neuron'):
            # Enviar dados para aprendizado de padrões
            learning_data = {
                'movement_patterns': self.movement_analytics,
                'successful_trajectories': [
                    t for t in self.dead_units 
                    if t.damage_dealt > t.damage_received
                ],
                'failed_trajectories': [
                    t for t in self.dead_units 
                    if t.damage_dealt < t.damage_received
                ]
            }
            self.brain.pattern_learning_neuron.receive_temporal_data(learning_data)
        
        if hasattr(self.brain, 'scenario_simulation_neuron'):
            # Enviar predições para simulação
            simulation_data = {
                'current_positions': insights['unit_positions'],
                'movement_predictions': insights['movement_predictions'],
                'threat_timelines': insights['threat_analysis']
            }
            self.brain.scenario_simulation_neuron.receive_temporal_data(simulation_data)
    
    # Interface pública para outros neurônios
    def get_unit_by_id(self, unit_id: str) -> Optional[UnitTrajectory]:
        """Retorna trajetória de uma unidade específica"""
        return self.active_units.get(unit_id)
    
    def get_units_in_area(self, center_x: float, center_y: float, radius: float) -> List[UnitTrajectory]:
        """Retorna unidades em uma área específica"""
        units_in_area = []
        
        for trajectory in self.active_units.values():
            if trajectory.snapshots:
                last_pos = trajectory.snapshots[-1].position
                distance = math.sqrt((last_pos.x - center_x)**2 + (last_pos.y - center_y)**2)
                
                if distance <= radius:
                    units_in_area.append(trajectory)
        
        return units_in_area
    
    def predict_collision(self, unit_id1: str, unit_id2: str) -> Optional[Tuple[Position, float]]:
        """Prediz se duas unidades vão colidir e quando"""
        
        if unit_id1 not in self.active_units or unit_id2 not in self.active_units:
            return None
        
        traj1 = self.active_units[unit_id1]
        traj2 = self.active_units[unit_id2]
        
        if not traj1.snapshots or not traj2.snapshots:
            return None
        
        # Usar predições de posição
        pred1 = self.position_predictions.get(unit_id1)
        pred2 = self.position_predictions.get(unit_id2)
        
        if not pred1 or not pred2:
            return None
        
        # Calcular se as trajetórias se cruzam
        distance = pred1.distance_to(pred2)
        
        if distance < 2.0:  # Threshold de colisão
            # Calcular ponto e tempo de colisão
            collision_x = (pred1.x + pred2.x) / 2
            collision_y = (pred1.y + pred2.y) / 2
            collision_time = (pred1.timestamp + pred2.timestamp) / 2
            
            collision_point = Position(collision_x, collision_y, collision_time)
            return collision_point, collision_time
        
        return None
    
    def get_temporal_summary(self) -> Dict[str, any]:
        """Retorna resumo temporal para debug e monitoramento"""
        
        return {
            'active_units': len(self.active_units),
            'dead_units': len(self.dead_units),
            'predictions_cached': len(self.position_predictions),
            'movement_analytics': self.movement_analytics,
            'memory_usage': {
                'trajectories': sum(len(t.snapshots) for t in self.active_units.values()),
                'dead_trajectories': sum(len(t.snapshots) for t in self.dead_units)
            }
        }


class TemporalTrackingNeuron:
    """Neurônio de Tracking Temporal - Interface para o cérebro neural"""
    
    def __init__(self, brain_interface=None):
        self.tracker = TemporalTracker(brain_interface)
        self.enabled = True
        self.status = "active"
    
    def process_game_state(self, game_state):
        """Processa estado do jogo e atualiza tracking temporal"""
        if not self.enabled:
            return {}
        
        try:
            return self.tracker.process_game_state(game_state)
        except Exception as e:
            self.status = "error"
            return {"error": str(e)}
    
    def get_unit_trajectories(self):
        """Retorna trajetórias de todas as unidades ativas"""
        return self.tracker.active_units
    
    def get_predictions(self):
        """Retorna predições de movimento"""
        return self.tracker.position_predictions
    
    def get_insights(self):
        """Retorna insights temporais"""
        return self.tracker.get_temporal_insights()
    
    def get_status(self):
        """Retorna status do neurônio"""
        return {
            "enabled": self.enabled,
            "status": self.status,
            "active_units": len(self.tracker.active_units),
            "predictions": len(self.tracker.position_predictions)
        }
    
    def enable(self, enabled=True):
        """Ativa/desativa o neurônio"""
        self.enabled = enabled
        self.status = "active" if enabled else "disabled"
    
    def reset(self):
        """Reseta o neurônio"""
        self.tracker = TemporalTracker(self.tracker.brain)
        self.status = "active"

