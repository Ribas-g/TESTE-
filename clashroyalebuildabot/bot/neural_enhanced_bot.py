"""
Bot Aprimorado com Sistema Neural
=================================

Este bot integra o sistema neural avançado com o bot original,
permitindo uma transição suave e compatibilidade total.
"""

import time
import threading
from typing import Dict, List, Optional, Any
from loguru import logger

from clashroyalebuildabot.bot.bot import Bot
from clashroyalebuildabot.namespaces import State
from clashroyalebuildabot.actions.generic.action import Action
from clashroyalebuildabot.neural_systems import NeuralIntegrator
from clashroyalebuildabot.utils.health_monitor import HealthMonitor


class NeuralEnhancedBot(Bot):
    """Bot aprimorado com sistema neural integrado"""
    
    def __init__(self, actions, config):
        # Inicializar bot original
        super().__init__(actions, config)
        
        # Configuração neural
        self.neural_config = config.get('neural_system', {})
        self.neural_enabled = self.neural_config.get('enabled', True)
        
        # Sistema neural
        self.neural_integrator: Optional[NeuralIntegrator] = None
        if self.neural_enabled:
            try:
                self.neural_integrator = NeuralIntegrator(self.neural_config)
                logger.info("Sistema Neural integrado com sucesso")
            except Exception as e:
                logger.error(f"Erro ao inicializar sistema neural: {e}")
                self.neural_enabled = False
        
        # Métricas de performance
        self.neural_performance = {
            'neural_decisions': 0,
            'original_decisions': 0,
            'neural_confidence_avg': 0.0,
            'decision_time_avg': 0.0
        }
        
        # Monitor de saúde neural
        self.neural_health_monitor = HealthMonitor(config)
        self.neural_health_monitor.add_health_callback(self._on_neural_health_issue)
        
        logger.info(f"Neural Enhanced Bot inicializado - Neural: {self.neural_enabled}")
    
    def get_actions(self):
        """Obtém ações disponíveis com sistema neural"""
        if not self.state:
            return []
        
        # Obter ações do sistema original
        original_actions = super().get_actions()
        
        # Se sistema neural está ativo, processar com ele
        if self.neural_enabled and self.neural_integrator:
            try:
                start_time = time.time()
                
                # Processar com sistema neural
                neural_action = self.neural_integrator.process_game_state(
                    self.state, original_actions
                )
                
                decision_time = time.time() - start_time
                self._update_performance_metrics(decision_time, True)
                
                if neural_action:
                    # Retornar ação neural se encontrada
                    return [neural_action]
                
            except Exception as e:
                logger.error(f"Erro no processamento neural: {e}")
                self._update_performance_metrics(0.0, False)
        
        # Fallback para sistema original
        self._update_performance_metrics(0.0, False)
        return original_actions
    
    def step(self):
        """Step aprimorado com sistema neural"""
        step_start_time = time.time()
        
        try:
            # Processar step normal
            super().step()
            
            # Processamento neural adicional
            if self.neural_enabled and self.neural_integrator:
                self._process_neural_step()
            
        except Exception as e:
            logger.error(f"Erro no step neural: {e}")
        finally:
            # Monitorar performance
            step_time = time.time() - step_start_time
            self._monitor_neural_performance(step_time)
    
    def _process_neural_step(self):
        """Processamento neural adicional no step"""
        try:
            # Atualizar estado neural se necessário
            if hasattr(self.neural_integrator, 'update_game_state'):
                self.neural_integrator.update_game_state(self.state)
            
            # Verificar se há decisões pendentes do sistema neural
            if hasattr(self.neural_integrator, 'process_pending_decisions'):
                pending_decisions = self.neural_integrator.process_pending_decisions()
                
                for decision in pending_decisions:
                    self._execute_neural_decision(decision)
                    
        except Exception as e:
            logger.error(f"Erro no processamento neural step: {e}")
    
    def _execute_neural_decision(self, decision):
        """Executa decisão do sistema neural"""
        try:
            if decision.action_type == 'play_card' and decision.card:
                # Encontrar ação correspondente
                actions = self.get_actions()
                for action in actions:
                    if action.CARD == decision.card:
                        self.play_action(action)
                        logger.info(f"Executada decisão neural: {decision.card.name}")
                        break
            
            elif decision.action_type == 'wait':
                # Aguardar tempo especificado
                time.sleep(decision.timing_delay)
                logger.info(f"Aguardando {decision.timing_delay}s (decisão neural)")
                
        except Exception as e:
            logger.error(f"Erro ao executar decisão neural: {e}")
    
    def _update_performance_metrics(self, decision_time: float, was_neural: bool):
        """Atualiza métricas de performance"""
        if was_neural:
            self.neural_performance['neural_decisions'] += 1
        else:
            self.neural_performance['original_decisions'] += 1
        
        # Atualizar tempo médio de decisão
        total_decisions = (self.neural_performance['neural_decisions'] + 
                          self.neural_performance['original_decisions'])
        
        if total_decisions > 0:
            current_avg = self.neural_performance['decision_time_avg']
            new_avg = (current_avg * (total_decisions - 1) + decision_time) / total_decisions
            self.neural_performance['decision_time_avg'] = new_avg
    
    def _monitor_neural_performance(self, step_time: float):
        """Monitora performance do sistema neural"""
        # Verificar se step está muito lento
        if step_time > 0.2:  # Mais de 200ms
            logger.warning(f"Step neural lento: {step_time:.3f}s")
            
            # Reduzir complexidade se necessário
            if self.neural_enabled and self.neural_integrator:
                self._optimize_neural_performance()
    
    def _optimize_neural_performance(self):
        """Otimiza performance do sistema neural"""
        try:
            # Reduzir complexidade se performance estiver ruim
            if hasattr(self.neural_integrator, 'optimize_performance'):
                self.neural_integrator.optimize_performance()
                logger.info("Performance neural otimizada")
        except Exception as e:
            logger.error(f"Erro na otimização neural: {e}")
    
    def _on_neural_health_issue(self, issue_type: str, value: float):
        """Callback para problemas de saúde neural"""
        logger.warning(f"Problema de saúde neural: {issue_type} = {value}")
        
        if issue_type == "high_cpu_usage" and value > 90:
            logger.warning("CPU muito alto, desabilitando sistema neural temporariamente")
            self._disable_neural_temporarily()
    
    def _disable_neural_temporarily(self):
        """Desabilita sistema neural temporariamente"""
        if self.neural_enabled:
            self.neural_enabled = False
            logger.info("Sistema neural desabilitado temporariamente")
            
            # Reabilitar após 30 segundos
            threading.Timer(30.0, self._reenable_neural).start()
    
    def _reenable_neural(self):
        """Reabilita sistema neural"""
        if not self.neural_enabled:
            self.neural_enabled = True
            logger.info("Sistema neural reabilitado")
    
    def get_neural_performance_report(self) -> Dict[str, Any]:
        """Retorna relatório de performance neural"""
        total_decisions = (self.neural_performance['neural_decisions'] + 
                          self.neural_performance['original_decisions'])
        
        neural_usage = 0.0
        if total_decisions > 0:
            neural_usage = self.neural_performance['neural_decisions'] / total_decisions
        
        report = {
            'neural_enabled': self.neural_enabled,
            'neural_usage_percentage': neural_usage * 100,
            'total_decisions': total_decisions,
            'neural_decisions': self.neural_performance['neural_decisions'],
            'original_decisions': self.neural_performance['original_decisions'],
            'decision_time_avg': self.neural_performance['decision_time_avg'],
            'neural_confidence_avg': self.neural_performance['neural_confidence_avg']
        }
        
        # Adicionar relatório do integrador se disponível
        if self.neural_integrator:
            integrator_report = self.neural_integrator.get_performance_report()
            report['integrator_report'] = integrator_report
        
        return report
    
    def enable_neural(self, enabled: bool = True):
        """Ativa/desativa sistema neural"""
        self.neural_enabled = enabled
        
        if self.neural_integrator:
            self.neural_integrator.enable_neural(enabled)
        
        logger.info(f"Sistema Neural {'ativado' if enabled else 'desativado'}")
    
    def update_neural_config(self, new_config: Dict[str, Any]):
        """Atualiza configuração neural"""
        self.neural_config.update(new_config)
        
        if self.neural_integrator:
            self.neural_integrator.update_config(new_config)
        
        logger.info("Configuração neural atualizada")
    
    def get_brain_status(self) -> Dict[str, Any]:
        """Retorna status do cérebro neural"""
        if self.neural_integrator and self.neural_integrator.brain:
            return self.neural_integrator.brain.get_brain_status()
        return {'status': 'neural_disabled'}
    
    def save_neural_state(self):
        """Salva estado do sistema neural"""
        if self.neural_integrator and self.neural_integrator.brain:
            try:
                self.neural_integrator.brain.save_brain_state()
                logger.info("Estado neural salvo com sucesso")
            except Exception as e:
                logger.error(f"Erro ao salvar estado neural: {e}")
    
    def load_neural_state(self):
        """Carrega estado do sistema neural"""
        if self.neural_integrator and self.neural_integrator.brain:
            try:
                self.neural_integrator.brain.load_brain_state()
                logger.info("Estado neural carregado com sucesso")
            except Exception as e:
                logger.error(f"Erro ao carregar estado neural: {e}")
    
    def stop(self):
        """Para o bot e salva estado neural"""
        # Salvar estado neural antes de parar
        self.save_neural_state()
        
        # Parar bot original (se método existir)
        try:
            super().stop()
        except AttributeError:
            logger.info("Método stop() não encontrado na classe pai")
        
        logger.info("Neural Enhanced Bot parado")
