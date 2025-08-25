"""
Sistema de Posicionamento Tático - Córtex Motor (Execução Precisa)
================================================================

Este sistema funciona como o córtex motor do cérebro do bot,
calculando posições ótimas para cada carta em cada situação.
"""

from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import numpy as np
from collections import defaultdict

from clashroyalebuildabot import Cards


class PositionType(Enum):
    """Tipos de posicionamento tático"""
    OFFENSIVE = "offensive"           # Posição ofensiva
    DEFENSIVE = "defensive"           # Posição defensiva
    SUPPORT = "support"               # Posição de suporte
    FLANKING = "flanking"            # Posição de flanqueamento
    BLOCKING = "blocking"            # Posição de bloqueio
    KITING = "kiting"                # Posição para atrair
    AMBUSH = "ambush"                # Posição de emboscada
    COUNTER = "counter"              # Posição de contra-ataque


class TerrainFeature(Enum):
    """Características do terreno"""
    BRIDGE = "bridge"                 # Ponte
    TOWER_RANGE = "tower_range"       # Alcance da torre
    RIVER = "river"                   # Rio
    SPAWN_ZONE = "spawn_zone"         # Zona de spawn
    SAFE_ZONE = "safe_zone"           # Zona segura
    DANGER_ZONE = "danger_zone"       # Zona perigosa


@dataclass
class Position:
    """Posição no campo de batalha"""
    x: float
    y: float
    
    def distance_to(self, other: 'Position') -> float:
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
    
    def angle_to(self, other: 'Position') -> float:
        return math.atan2(other.y - self.y, other.x - self.x)
    
    def is_in_range(self, center: 'Position', radius: float) -> bool:
        return self.distance_to(center) <= radius


@dataclass
class TacticalZone:
    """Zona tática no campo"""
    center: Position
    radius: float
    zone_type: TerrainFeature
    priority: float = 1.0
    active: bool = True
    
    def contains_position(self, pos: Position) -> bool:
        return pos.is_in_range(self.center, self.radius)


@dataclass
class PositionCandidate:
    """Candidato a posição com análise tática"""
    position: Position
    position_type: PositionType
    score: float
    
    # Análise tática
    offensive_value: float = 0.0
    defensive_value: float = 0.0
    support_value: float = 0.0
    risk_level: float = 0.0
    
    # Contexto
    distance_to_enemies: float = 0.0
    distance_to_allies: float = 0.0
    distance_to_towers: float = 0.0
    terrain_bonus: float = 0.0
    
    # Sinergia
    synergy_score: float = 0.0
    counter_potential: float = 0.0
    
    # Metadados
    reasoning: List[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class UnitContext:
    """Contexto de uma unidade para posicionamento"""
    card: Cards
    current_position: Optional[Position]
    hp_percentage: float
    is_enemy: bool
    target_id: Optional[str]
    movement_speed: float
    attack_range: float
    
    # Estado tático
    role: str = "unknown"  # tank, support, dps, etc.
    threat_level: float = 0.0
    value: float = 0.0


class TacticalPositioningNeuron:
    """Sistema principal de posicionamento tático - Córtex Motor"""
    
    def __init__(self, brain_interface):
        # Interface com o cérebro principal
        self.brain = brain_interface
        
        # Mapa tático do campo
        self.field_width = 18.0
        self.field_height = 32.0
        self.tactical_zones = self._initialize_tactical_zones()
        
        # Base de conhecimento posicional
        self.position_database = self._initialize_position_database()
        self.synergy_matrix = self._initialize_synergy_matrix()
        
        # Histórico de posicionamentos
        self.position_history: List[Dict[str, Any]] = []
        self.position_performance: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            'total_uses': 0,
            'successful_uses': 0,
            'success_rate': 0.0,
            'average_value': 0.0,
            'best_contexts': [],
            'position_heatmap': np.zeros((32, 18))  # y, x
        })
        
        # Cache de cálculos
        self.position_cache: Dict[str, List[PositionCandidate]] = {}
        self.cache_timestamp = 0.0
        self.cache_duration = 1.0  # 1 segundo
        
        # Configurações
        self.grid_resolution = 0.5  # Resolução da grade de posições
        self.max_candidates = 20    # Máximo de candidatos a avaliar
        self.min_distance_between_units = 1.5  # Distância mínima entre unidades
        
        # Pesos para cálculo de score
        self.scoring_weights = {
            'offensive_value': 0.25,
            'defensive_value': 0.25,
            'support_value': 0.20,
            'risk_level': -0.15,  # Negativo porque risco é ruim
            'synergy_score': 0.20,
            'terrain_bonus': 0.10,
            'counter_potential': 0.15
        }
    
    def calculate_optimal_position(self, card: Cards, position_type: PositionType,
                                 current_units: List[UnitContext],
                                 context: Dict[str, Any]) -> PositionCandidate:
        """
        Calcula posição ótima para uma carta em um contexto específico
        
        Args:
            card: Carta a ser posicionada
            position_type: Tipo de posicionamento desejado
            current_units: Unidades atualmente no campo
            context: Contexto adicional (elixir, fase do jogo, etc.)
            
        Returns:
            Melhor candidato a posição
        """
        
        # Verificar cache primeiro
        cache_key = self._generate_position_cache_key(card, position_type, current_units)
        
        if (cache_key in self.position_cache and 
            time.time() - self.cache_timestamp < self.cache_duration):
            candidates = self.position_cache[cache_key]
            if candidates:
                return candidates[0]  # Melhor candidato
        
        # Gerar candidatos a posição
        candidates = self._generate_position_candidates(card, position_type, current_units, context)
        
        # Avaliar cada candidato
        for candidate in candidates:
            self._evaluate_position_candidate(candidate, card, current_units, context)
        
        # Ordenar por score
        candidates.sort(key=lambda x: x.score, reverse=True)
        
        # Armazenar no cache
        self.position_cache[cache_key] = candidates
        self.cache_timestamp = time.time()
        
        # Comunicar com outros neurônios
        if candidates:
            self._communicate_position_decision(candidates[0], card, context)
            return candidates[0]
        
        # Fallback para posição padrão
        return self._get_default_position(card, position_type)
    
    def _generate_position_candidates(self, card: Cards, position_type: PositionType,
                                    current_units: List[UnitContext],
                                    context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera candidatos a posição baseado no tipo tático"""
        
        candidates = []
        
        if position_type == PositionType.OFFENSIVE:
            candidates.extend(self._generate_offensive_positions(card, current_units, context))
        
        elif position_type == PositionType.DEFENSIVE:
            candidates.extend(self._generate_defensive_positions(card, current_units, context))
        
        elif position_type == PositionType.SUPPORT:
            candidates.extend(self._generate_support_positions(card, current_units, context))
        
        elif position_type == PositionType.FLANKING:
            candidates.extend(self._generate_flanking_positions(card, current_units, context))
        
        elif position_type == PositionType.BLOCKING:
            candidates.extend(self._generate_blocking_positions(card, current_units, context))
        
        elif position_type == PositionType.KITING:
            candidates.extend(self._generate_kiting_positions(card, current_units, context))
        
        elif position_type == PositionType.COUNTER:
            candidates.extend(self._generate_counter_positions(card, current_units, context))
        
        # Filtrar posições inválidas
        candidates = self._filter_invalid_positions(candidates, current_units)
        
        # Limitar número de candidatos
        return candidates[:self.max_candidates]
    
    def _generate_offensive_positions(self, card: Cards, current_units: List[UnitContext],
                                    context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições ofensivas"""
        
        candidates = []
        card_data = self.position_database.get(card, {})
        
        # Posições próximas às pontes para ataques rápidos
        bridge_positions = [
            Position(3.5, 16), Position(14.5, 16),  # Pontes
            Position(9, 18)  # Centro ofensivo
        ]
        
        for pos in bridge_positions:
            candidate = PositionCandidate(
                position=pos,
                position_type=PositionType.OFFENSIVE,
                score=0.0
            )
            
            # Calcular valor ofensivo baseado na proximidade às torres inimigas
            enemy_towers = [Position(3, 26), Position(15, 26), Position(9, 30)]
            min_distance_to_tower = min(pos.distance_to(tower) for tower in enemy_towers)
            candidate.offensive_value = max(0, 1.0 - (min_distance_to_tower / 15.0))
            
            # Bônus para cartas de ataque rápido
            if card in [Cards.HOG_RIDER, Cards.BALLOON, Cards.MINER]:
                candidate.offensive_value += 0.3
            
            candidates.append(candidate)
        
        # Posições baseadas em tanques existentes (para suporte)
        our_tanks = [unit for unit in current_units 
                    if not unit.is_enemy and unit.role == "tank"]
        
        for tank in our_tanks:
            if tank.current_position:
                # Posição atrás do tanque
                support_pos = Position(
                    tank.current_position.x,
                    tank.current_position.y - 2.0
                )
                
                candidate = PositionCandidate(
                    position=support_pos,
                    position_type=PositionType.OFFENSIVE,
                    score=0.0
                )
                
                candidate.offensive_value = 0.8
                candidate.support_value = 0.6
                candidates.append(candidate)
        
        return candidates
    
    def _generate_defensive_positions(self, card: Cards, current_units: List[UnitContext],
                                    context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições defensivas"""
        
        candidates = []
        
        # Identificar ameaças inimigas
        enemy_threats = [unit for unit in current_units 
                        if unit.is_enemy and unit.threat_level > 0.5]
        
        if not enemy_threats:
            # Posições defensivas padrão
            default_positions = [
                Position(6, 12), Position(12, 12),  # Defesas laterais
                Position(9, 10)  # Defesa central
            ]
            
            for pos in default_positions:
                candidate = PositionCandidate(
                    position=pos,
                    position_type=PositionType.DEFENSIVE,
                    score=0.0
                )
                candidate.defensive_value = 0.7
                candidates.append(candidate)
        
        else:
            # Posições baseadas nas ameaças
            for threat in enemy_threats:
                if threat.current_position:
                    # Calcular posição de interceptação
                    intercept_pos = self._calculate_intercept_position(
                        threat.current_position, threat.movement_speed
                    )
                    
                    candidate = PositionCandidate(
                        position=intercept_pos,
                        position_type=PositionType.DEFENSIVE,
                        score=0.0
                    )
                    
                    # Valor defensivo baseado na ameaça
                    candidate.defensive_value = threat.threat_level
                    
                    # Bônus para contadores específicos
                    if self._is_good_counter(card, threat.card):
                        candidate.counter_potential = 0.8
                    
                    candidates.append(candidate)
        
        return candidates
    
    def _generate_support_positions(self, card: Cards, current_units: List[UnitContext],
                                  context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições de suporte"""
        
        candidates = []
        
        # Encontrar unidades que precisam de suporte
        our_units = [unit for unit in current_units if not unit.is_enemy]
        
        for unit in our_units:
            if unit.current_position and unit.role in ["tank", "dps"]:
                # Posições de suporte ao redor da unidade
                support_positions = [
                    Position(unit.current_position.x - 2, unit.current_position.y),
                    Position(unit.current_position.x + 2, unit.current_position.y),
                    Position(unit.current_position.x, unit.current_position.y - 2),
                    Position(unit.current_position.x, unit.current_position.y + 1)
                ]
                
                for pos in support_positions:
                    if self._is_valid_position(pos):
                        candidate = PositionCandidate(
                            position=pos,
                            position_type=PositionType.SUPPORT,
                            score=0.0
                        )
                        
                        # Valor de suporte baseado na importância da unidade
                        candidate.support_value = unit.value * 0.8
                        
                        # Calcular sinergia
                        candidate.synergy_score = self._calculate_synergy(card, unit.card)
                        
                        candidates.append(candidate)
        
        return candidates
    
    def _generate_flanking_positions(self, card: Cards, current_units: List[UnitContext],
                                   context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições de flanqueamento"""
        
        candidates = []
        
        # Identificar grupos inimigos para flanquear
        enemy_units = [unit for unit in current_units if unit.is_enemy]
        
        if enemy_units:
            # Calcular centro de massa dos inimigos
            avg_x = sum(unit.current_position.x for unit in enemy_units 
                       if unit.current_position) / len(enemy_units)
            avg_y = sum(unit.current_position.y for unit in enemy_units 
                       if unit.current_position) / len(enemy_units)
            
            enemy_center = Position(avg_x, avg_y)
            
            # Posições de flanqueamento (laterais)
            flank_positions = [
                Position(max(1, enemy_center.x - 4), enemy_center.y),
                Position(min(17, enemy_center.x + 4), enemy_center.y),
                Position(enemy_center.x, max(1, enemy_center.y - 3))
            ]
            
            for pos in flank_positions:
                candidate = PositionCandidate(
                    position=pos,
                    position_type=PositionType.FLANKING,
                    score=0.0
                )
                
                # Valor ofensivo do flanqueamento
                candidate.offensive_value = 0.7
                
                # Bônus para unidades rápidas
                if card in [Cards.HOG_RIDER, Cards.MINIONS, Cards.GOBLINS]:
                    candidate.offensive_value += 0.2
                
                candidates.append(candidate)
        
        return candidates
    
    def _generate_blocking_positions(self, card: Cards, current_units: List[UnitContext],
                                   context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições de bloqueio"""
        
        candidates = []
        
        # Identificar unidades inimigas que precisam ser bloqueadas
        enemy_threats = [unit for unit in current_units 
                        if unit.is_enemy and unit.threat_level > 0.6]
        
        for threat in enemy_threats:
            if threat.current_position:
                # Calcular posição de bloqueio entre ameaça e nossas torres
                our_towers = [Position(3, 6), Position(15, 6), Position(9, 2)]
                closest_tower = min(our_towers, 
                                  key=lambda t: t.distance_to(threat.current_position))
                
                # Posição no meio do caminho
                block_x = (threat.current_position.x + closest_tower.x) / 2
                block_y = (threat.current_position.y + closest_tower.y) / 2
                
                candidate = PositionCandidate(
                    position=Position(block_x, block_y),
                    position_type=PositionType.BLOCKING,
                    score=0.0
                )
                
                candidate.defensive_value = threat.threat_level
                
                # Bônus para tanques e buildings
                if card in [Cards.GIANT, Cards.CANNON, Cards.TESLA]:
                    candidate.defensive_value += 0.3
                
                candidates.append(candidate)
        
        return candidates
    
    def _generate_kiting_positions(self, card: Cards, current_units: List[UnitContext],
                                 context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições para atrair (kiting)"""
        
        candidates = []
        
        # Kiting é útil contra unidades corpo a corpo
        enemy_melee = [unit for unit in current_units 
                      if unit.is_enemy and unit.attack_range <= 1.5]
        
        for melee_unit in enemy_melee:
            if melee_unit.current_position:
                # Posições que atraem a unidade para longe das torres
                kite_positions = [
                    Position(melee_unit.current_position.x - 3, melee_unit.current_position.y + 2),
                    Position(melee_unit.current_position.x + 3, melee_unit.current_position.y + 2)
                ]
                
                for pos in kite_positions:
                    if self._is_valid_position(pos):
                        candidate = PositionCandidate(
                            position=pos,
                            position_type=PositionType.KITING,
                            score=0.0
                        )
                        
                        candidate.defensive_value = 0.6
                        
                        # Bônus para unidades ranged
                        if card in [Cards.MUSKETEER, Cards.ARCHERS, Cards.WIZARD]:
                            candidate.defensive_value += 0.3
                        
                        candidates.append(candidate)
        
        return candidates
    
    def _generate_counter_positions(self, card: Cards, current_units: List[UnitContext],
                                  context: Dict[str, Any]) -> List[PositionCandidate]:
        """Gera posições de contra-ataque"""
        
        candidates = []
        
        # Contra-ataques são eficazes quando inimigo gastou muito elixir
        enemy_elixir = context.get('enemy_elixir', 5)
        
        if enemy_elixir <= 3:  # Inimigo com pouco elixir
            # Posições agressivas para contra-ataque
            counter_positions = [
                Position(3.5, 18), Position(14.5, 18),  # Pontes
                Position(6, 20), Position(12, 20)       # Posições avançadas
            ]
            
            for pos in counter_positions:
                candidate = PositionCandidate(
                    position=pos,
                    position_type=PositionType.COUNTER,
                    score=0.0
                )
                
                candidate.offensive_value = 0.8
                
                # Bônus baseado na diferença de elixir
                our_elixir = context.get('our_elixir', 5)
                elixir_advantage = our_elixir - enemy_elixir
                candidate.offensive_value += min(0.3, elixir_advantage * 0.1)
                
                candidates.append(candidate)
        
        return candidates
    
    def _evaluate_position_candidate(self, candidate: PositionCandidate, card: Cards,
                                   current_units: List[UnitContext], context: Dict[str, Any]):
        """Avalia um candidato a posição"""
        
        # Calcular distâncias
        candidate.distance_to_enemies = self._calculate_distance_to_enemies(
            candidate.position, current_units
        )
        candidate.distance_to_allies = self._calculate_distance_to_allies(
            candidate.position, current_units
        )
        candidate.distance_to_towers = self._calculate_distance_to_towers(
            candidate.position
        )
        
        # Calcular bônus de terreno
        candidate.terrain_bonus = self._calculate_terrain_bonus(candidate.position)
        
        # Calcular nível de risco
        candidate.risk_level = self._calculate_risk_level(candidate.position, current_units)
        
        # Aplicar conhecimento histórico
        self._apply_historical_knowledge(candidate, card, context)
        
        # Calcular score final
        candidate.score = self._calculate_final_score(candidate)
        
        # Gerar explicação
        candidate.reasoning = self._generate_position_reasoning(candidate, card)
        
        # Calcular confiança
        candidate.confidence = self._calculate_position_confidence(candidate, context)
    
    def _calculate_distance_to_enemies(self, position: Position, 
                                     current_units: List[UnitContext]) -> float:
        """Calcula distância média aos inimigos"""
        
        enemy_positions = [unit.current_position for unit in current_units 
                          if unit.is_enemy and unit.current_position]
        
        if not enemy_positions:
            return 10.0  # Distância padrão se não há inimigos
        
        distances = [position.distance_to(pos) for pos in enemy_positions]
        return sum(distances) / len(distances)
    
    def _calculate_distance_to_allies(self, position: Position, 
                                    current_units: List[UnitContext]) -> float:
        """Calcula distância média aos aliados"""
        
        ally_positions = [unit.current_position for unit in current_units 
                         if not unit.is_enemy and unit.current_position]
        
        if not ally_positions:
            return 5.0  # Distância padrão se não há aliados
        
        distances = [position.distance_to(pos) for pos in ally_positions]
        return sum(distances) / len(distances)
    
    def _calculate_distance_to_towers(self, position: Position) -> float:
        """Calcula distância às torres inimigas"""
        
        enemy_towers = [Position(3, 26), Position(15, 26), Position(9, 30)]
        distances = [position.distance_to(tower) for tower in enemy_towers]
        return min(distances)  # Distância à torre mais próxima
    
    def _calculate_terrain_bonus(self, position: Position) -> float:
        """Calcula bônus baseado no terreno"""
        
        bonus = 0.0
        
        # Verificar zonas táticas
        for zone in self.tactical_zones:
            if zone.contains_position(position) and zone.active:
                if zone.zone_type == TerrainFeature.SAFE_ZONE:
                    bonus += 0.2
                elif zone.zone_type == TerrainFeature.DANGER_ZONE:
                    bonus -= 0.3
                elif zone.zone_type == TerrainFeature.BRIDGE:
                    bonus += 0.1  # Bônus pequeno para controle de ponte
        
        return bonus
    
    def _calculate_risk_level(self, position: Position, 
                            current_units: List[UnitContext]) -> float:
        """Calcula nível de risco da posição"""
        
        risk = 0.0
        
        # Risco baseado em torres inimigas
        enemy_towers = [Position(3, 26), Position(15, 26), Position(9, 30)]
        for tower in enemy_towers:
            distance = position.distance_to(tower)
            if distance < 7.0:  # Alcance da torre
                risk += max(0, 0.5 - (distance / 14.0))
        
        # Risco baseado em unidades inimigas
        enemy_units = [unit for unit in current_units if unit.is_enemy]
        for unit in enemy_units:
            if unit.current_position:
                distance = position.distance_to(unit.current_position)
                if distance < unit.attack_range + 2.0:
                    risk += unit.threat_level * max(0, 0.3 - (distance / 10.0))
        
        return min(1.0, risk)
    
    def _apply_historical_knowledge(self, candidate: PositionCandidate, card: Cards,
                                  context: Dict[str, Any]):
        """Aplica conhecimento histórico sobre posicionamentos"""
        
        card_name = card.name if hasattr(card, 'name') else str(card)
        card_history = self.position_performance.get(card_name, {})
        
        if card_history.get('total_uses', 0) > 0:
            # Verificar heatmap de posições bem-sucedidas
            heatmap = card_history.get('position_heatmap', np.zeros((32, 18)))
            
            # Converter posição para índices do heatmap
            y_idx = int(candidate.position.y)
            x_idx = int(candidate.position.x)
            
            if 0 <= y_idx < 32 and 0 <= x_idx < 18:
                historical_success = heatmap[y_idx, x_idx]
                
                # Aplicar bônus baseado no histórico
                if historical_success > 0.7:
                    candidate.score += 0.2
                elif historical_success < 0.3:
                    candidate.score -= 0.1
    
    def _calculate_final_score(self, candidate: PositionCandidate) -> float:
        """Calcula score final do candidato"""
        
        score = 0.0
        
        # Aplicar pesos aos diferentes fatores
        for factor, weight in self.scoring_weights.items():
            value = getattr(candidate, factor, 0.0)
            score += value * weight
        
        # Normalizar score
        return max(0.0, min(1.0, score))
    
    def _generate_position_reasoning(self, candidate: PositionCandidate, 
                                   card: Cards) -> List[str]:
        """Gera explicação textual para a posição"""
        
        reasoning = []
        
        card_name = card.name if hasattr(card, 'name') else str(card)
        reasoning.append(f"Posição {candidate.position_type.value} para {card_name}")
        
        if candidate.offensive_value > 0.6:
            reasoning.append(f"Alto valor ofensivo ({candidate.offensive_value:.2f})")
        
        if candidate.defensive_value > 0.6:
            reasoning.append(f"Boa posição defensiva ({candidate.defensive_value:.2f})")
        
        if candidate.support_value > 0.5:
            reasoning.append(f"Suporte eficaz ({candidate.support_value:.2f})")
        
        if candidate.synergy_score > 0.6:
            reasoning.append(f"Boa sinergia com outras unidades ({candidate.synergy_score:.2f})")
        
        if candidate.risk_level > 0.7:
            reasoning.append(f"⚠️ Alto risco ({candidate.risk_level:.2f})")
        elif candidate.risk_level < 0.3:
            reasoning.append(f"✅ Baixo risco ({candidate.risk_level:.2f})")
        
        if candidate.terrain_bonus > 0.1:
            reasoning.append(f"Bônus de terreno ({candidate.terrain_bonus:.2f})")
        
        return reasoning
    
    def _calculate_position_confidence(self, candidate: PositionCandidate, 
                                     context: Dict[str, Any]) -> float:
        """Calcula confiança na posição"""
        
        confidence = 0.8  # Base
        
        # Reduzir confiança se há muita incerteza
        if candidate.risk_level > 0.8:
            confidence -= 0.2
        
        # Aumentar confiança se há dados históricos
        card_name = context.get('card_name', '')
        if card_name in self.position_performance:
            history = self.position_performance[card_name]
            if history.get('total_uses', 0) > 10:
                confidence += 0.1
        
        # Ajustar baseado na qualidade dos dados de entrada
        unit_count = len(context.get('current_units', []))
        if unit_count < 3:  # Poucos dados para análise
            confidence -= 0.1
        
        return max(0.1, min(1.0, confidence))
    
    def _filter_invalid_positions(self, candidates: List[PositionCandidate],
                                current_units: List[UnitContext]) -> List[PositionCandidate]:
        """Filtra posições inválidas"""
        
        valid_candidates = []
        
        for candidate in candidates:
            if self._is_valid_position(candidate.position):
                # Verificar se não está muito próxima de outras unidades
                too_close = False
                for unit in current_units:
                    if (unit.current_position and 
                        candidate.position.distance_to(unit.current_position) < self.min_distance_between_units):
                        too_close = True
                        break
                
                if not too_close:
                    valid_candidates.append(candidate)
        
        return valid_candidates
    
    def _is_valid_position(self, position: Position) -> bool:
        """Verifica se posição é válida no campo"""
        
        return (0 <= position.x <= self.field_width and 
                0 <= position.y <= self.field_height)
    
    def _calculate_intercept_position(self, threat_position: Position, 
                                    threat_speed: float) -> Position:
        """Calcula posição de interceptação de uma ameaça"""
        
        # Simplificado - calcular posição entre ameaça e nossas torres
        our_towers = [Position(3, 6), Position(15, 6), Position(9, 2)]
        closest_tower = min(our_towers, key=lambda t: t.distance_to(threat_position))
        
        # Posição 70% do caminho da ameaça até a torre
        intercept_x = threat_position.x + 0.7 * (closest_tower.x - threat_position.x)
        intercept_y = threat_position.y + 0.7 * (closest_tower.y - threat_position.y)
        
        return Position(intercept_x, intercept_y)
    
    def _is_good_counter(self, our_card: Cards, enemy_card: Cards) -> bool:
        """Verifica se nossa carta é um bom contador para a carta inimiga"""
        
        # Base de conhecimento de contadores
        counters = {
            Cards.MINIPEKKA: [Cards.GIANT, Cards.GOLEM, Cards.PEKKA],
            Cards.ARCHERS: [Cards.MINIONS, Cards.BABY_DRAGON],
            Cards.CANNON: [Cards.HOG_RIDER, Cards.GIANT],
            Cards.MUSKETEER: [Cards.BABY_DRAGON, Cards.MINIONS, Cards.BALLOON]
        }
        
        return enemy_card in counters.get(our_card, [])
    
    def _calculate_synergy(self, card1: Cards, card2: Cards) -> float:
        """Calcula sinergia entre duas cartas"""
        
        synergy_pairs = {
            (Cards.GIANT, Cards.MUSKETEER): 0.9,
            (Cards.GIANT, Cards.WIZARD): 0.8,
            (Cards.HOG_RIDER, Cards.ICE_SPIRIT): 0.8,
            (Cards.BALLOON, Cards.FREEZE): 0.9,
            (Cards.GOLEM, Cards.NIGHT_WITCH): 0.9
        }
        
        # Verificar ambas as direções
        return max(
            synergy_pairs.get((card1, card2), 0.0),
            synergy_pairs.get((card2, card1), 0.0)
        )
    
    def _get_default_position(self, card: Cards, position_type: PositionType) -> PositionCandidate:
        """Retorna posição padrão como fallback"""
        
        default_positions = {
            PositionType.OFFENSIVE: Position(9, 18),
            PositionType.DEFENSIVE: Position(9, 12),
            PositionType.SUPPORT: Position(9, 14),
            PositionType.FLANKING: Position(6, 16),
            PositionType.BLOCKING: Position(9, 10),
            PositionType.KITING: Position(12, 14),
            PositionType.COUNTER: Position(9, 18)
        }
        
        default_pos = default_positions.get(position_type, Position(9, 16))
        
        return PositionCandidate(
            position=default_pos,
            position_type=position_type,
            score=0.5,
            confidence=0.6,
            reasoning=[f"Posição padrão para {position_type.value if hasattr(position_type, 'value') else str(position_type)}"]
        )
    
    def _initialize_tactical_zones(self) -> List[TacticalZone]:
        """Inicializa zonas táticas do campo"""
        
        zones = []
        
        # Zonas de ponte
        zones.append(TacticalZone(Position(3.5, 16), 2.0, TerrainFeature.BRIDGE, 1.2))
        zones.append(TacticalZone(Position(14.5, 16), 2.0, TerrainFeature.BRIDGE, 1.2))
        
        # Zonas de alcance das torres
        zones.append(TacticalZone(Position(3, 6), 7.0, TerrainFeature.TOWER_RANGE, 0.8))
        zones.append(TacticalZone(Position(15, 6), 7.0, TerrainFeature.TOWER_RANGE, 0.8))
        zones.append(TacticalZone(Position(9, 2), 7.0, TerrainFeature.TOWER_RANGE, 0.8))
        
        # Torres inimigas
        zones.append(TacticalZone(Position(3, 26), 7.0, TerrainFeature.DANGER_ZONE, 0.7))
        zones.append(TacticalZone(Position(15, 26), 7.0, TerrainFeature.DANGER_ZONE, 0.7))
        zones.append(TacticalZone(Position(9, 30), 7.0, TerrainFeature.DANGER_ZONE, 0.6))
        
        # Zona segura (nossa retaguarda)
        zones.append(TacticalZone(Position(9, 8), 6.0, TerrainFeature.SAFE_ZONE, 1.1))
        
        return zones
    
    def _initialize_position_database(self) -> Dict[Cards, Dict[str, Any]]:
        """Inicializa base de dados de posicionamento por carta"""
        
        return {
            Cards.GIANT: {
                'preferred_positions': [PositionType.OFFENSIVE, PositionType.BLOCKING],
                'avoid_positions': [PositionType.KITING],
                'optimal_distance_to_support': 2.0,
                'role': 'tank'
            },
            Cards.MUSKETEER: {
                'preferred_positions': [PositionType.SUPPORT, PositionType.DEFENSIVE],
                'avoid_positions': [PositionType.BLOCKING],
                'optimal_distance_to_tank': 3.0,
                'role': 'ranged_dps'
            },
            Cards.HOG_RIDER: {
                'preferred_positions': [PositionType.OFFENSIVE, PositionType.COUNTER, PositionType.FLANKING],
                'avoid_positions': [PositionType.DEFENSIVE],
                'speed_bonus': 0.6,
                'role': 'fast_attacker'
            },
            Cards.ARCHERS: {
                'preferred_positions': [PositionType.DEFENSIVE, PositionType.SUPPORT],
                'avoid_positions': [PositionType.OFFENSIVE],
                'anti_air_bonus': 0.4,
                'role': 'ranged_support'
            },
            Cards.CANNON: {
                'preferred_positions': [PositionType.DEFENSIVE, PositionType.BLOCKING],
                'avoid_positions': [PositionType.OFFENSIVE, PositionType.FLANKING],
                'building_bonus': 0.3,
                'role': 'defensive_building'
            }
        }
    
    def _initialize_synergy_matrix(self) -> Dict[Tuple[Cards, Cards], float]:
        """Inicializa matriz de sinergia entre cartas"""
        
        return {
            (Cards.GIANT, Cards.MUSKETEER): 0.9,
            (Cards.GIANT, Cards.WIZARD): 0.8,
            (Cards.GIANT, Cards.BOMBER): 0.7,
            (Cards.HOG_RIDER, Cards.ICE_SPIRIT): 0.8,
            (Cards.HOG_RIDER, Cards.GOBLINS): 0.6,
            (Cards.BALLOON, Cards.FREEZE): 0.9,
            (Cards.BALLOON, Cards.LUMBERJACK): 0.8,
            (Cards.GOLEM, Cards.NIGHT_WITCH): 0.9,
            (Cards.GOLEM, Cards.BABY_DRAGON): 0.7,
            (Cards.PEKKA, Cards.WIZARD): 0.8,
            (Cards.X_BOW, Cards.TESLA): 0.8,
            (Cards.MORTAR, Cards.ARCHERS): 0.7
        }
    
    def _generate_position_cache_key(self, card: Cards, position_type: PositionType,
                                   current_units: List[UnitContext]) -> str:
        """Gera chave para cache de posições"""
        
        # Simplificar estado para chave
        enemy_count = len([u for u in current_units if u.is_enemy])
        ally_count = len([u for u in current_units if not u.is_enemy])
        
        card_name = card.name if hasattr(card, 'name') else str(card)
        position_type_value = position_type.value if hasattr(position_type, 'value') else str(position_type)
        return f"{card_name}_{position_type_value}_{enemy_count}_{ally_count}"
    
    def _communicate_position_decision(self, position: PositionCandidate, 
                                     card: Cards, context: Dict[str, Any]):
        """Comunica decisão de posicionamento com outros neurônios"""
        
        if hasattr(self.brain, 'receive_position_decision'):
            decision_data = {
                'card': card,
                'position': position,
                'context': context,
                'reasoning': position.reasoning
            }
            self.brain.receive_position_decision(decision_data)
    
    def record_position_outcome(self, card: Cards, position: Position, 
                              outcome_score: float, context: Dict[str, Any]):
        """Registra resultado de um posicionamento para aprendizado"""
        
        card_name = card.name if hasattr(card, 'name') else str(card)
        card_history = self.position_performance[card_name]
        card_history['total_uses'] += 1
        
        if outcome_score > 0.6:  # Considerado sucesso
            card_history['successful_uses'] += 1
        
        # Atualizar taxa de sucesso
        card_history['success_rate'] = (
            card_history['successful_uses'] / card_history['total_uses']
        )
        
        # Atualizar valor médio
        card_history['average_value'] = (
            (card_history['average_value'] * (card_history['total_uses'] - 1) + outcome_score) /
            card_history['total_uses']
        )
        
        # Atualizar heatmap
        y_idx = int(position.y)
        x_idx = int(position.x)
        
        if 0 <= y_idx < 32 and 0 <= x_idx < 18:
            heatmap = card_history['position_heatmap']
            current_value = heatmap[y_idx, x_idx]
            
            # Média móvel
            alpha = 0.1  # Taxa de aprendizado
            heatmap[y_idx, x_idx] = (1 - alpha) * current_value + alpha * outcome_score
        
        # Registrar contexto bem-sucedido
        if outcome_score > 0.7:
            card_history['best_contexts'].append({
                'context': context,
                'score': outcome_score,
                'position': (position.x, position.y)
            })
            
            # Manter apenas melhores 20 contextos
            card_history['best_contexts'].sort(key=lambda x: x['score'], reverse=True)
            card_history['best_contexts'] = card_history['best_contexts'][:20]
    
    def get_positioning_summary(self) -> Dict[str, Any]:
        """Retorna resumo do sistema de posicionamento"""
        
        return {
            'tactical_zones': len(self.tactical_zones),
            'cached_positions': len(self.position_cache),
            'cards_with_history': len(self.position_performance),
            'total_position_records': sum(
                history.get('total_uses', 0) 
                for history in self.position_performance.values()
            ),
            'average_success_rate': sum(
                history.get('success_rate', 0) 
                for history in self.position_performance.values()
            ) / max(1, len(self.position_performance)),
            'scoring_weights': self.scoring_weights,
            'field_dimensions': (self.field_width, self.field_height)
        }

