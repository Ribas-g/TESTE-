"""
Exemplo de Uso do Sistema Neural
===============================

Este script demonstra como usar o sistema neural integrado
com o bot de Clash Royale.
"""

import time
import yaml
from loguru import logger

from clashroyalebuildabot.neural_systems import NeuralIntegrator, NeuralBrainCore
from clashroyalebuildabot.bot.neural_enhanced_bot import NeuralEnhancedBot
from clashroyalebuildabot.deck_manager import DeckManager


def load_neural_config():
    """Carrega configuração neural"""
    try:
        with open('clashroyalebuildabot/neural_systems/neural_config.yaml', 'r') as file:
            config = yaml.safe_load(file)
        return config
    except Exception as e:
        logger.error(f"Erro ao carregar configuração neural: {e}")
        return {}


def example_basic_usage():
    """Exemplo básico de uso do sistema neural"""
    print("🧠 Exemplo Básico - Sistema Neural")
    print("=" * 50)
    
    # Carregar configuração
    config = load_neural_config()
    
    # Criar integrador neural
    neural_integrator = NeuralIntegrator(config)
    
    print("✅ Integrador Neural criado com sucesso")
    print(f"📊 Status: {neural_integrator.neural_enabled}")
    
    # Simular estado do jogo
    simulated_state = create_simulated_game_state()
    
    # Processar com sistema neural
    print("\n🔄 Processando estado do jogo...")
    decision = neural_integrator.process_game_state(simulated_state, [])
    
    if decision:
        print(f"🎯 Decisão Neural: {decision}")
    else:
        print("❌ Nenhuma decisão neural tomada")
    
    # Obter relatório de performance
    report = neural_integrator.get_performance_report()
    print(f"\n📈 Relatório de Performance:")
    print(f"   - Uso Neural: {report['neural_usage_percentage']:.1f}%")
    print(f"   - Total Decisões: {report['total_decisions']}")
    print(f"   - Confiança Média: {report['average_confidence']:.2f}")


def example_enhanced_bot():
    """Exemplo de uso do bot aprimorado"""
    print("\n🤖 Exemplo - Bot Aprimorado com Neural")
    print("=" * 50)
    
    # Carregar configuração
    config = load_neural_config()
    
    # Carregar deck
    deck_manager = DeckManager()
    actions = deck_manager.get_deck_actions()
    
    # Criar bot aprimorado
    neural_bot = NeuralEnhancedBot(actions, config)
    
    print("✅ Bot Neural criado com sucesso")
    print(f"🧠 Sistema Neural: {'Ativado' if neural_bot.neural_enabled else 'Desativado'}")
    
    # Simular alguns steps
    print("\n🔄 Simulando steps do bot...")
    for i in range(5):
        print(f"   Step {i+1}: Processando...")
        # neural_bot.step()  # Descomentar para executar realmente
        time.sleep(0.1)
    
    # Obter relatório de performance
    report = neural_bot.get_neural_performance_report()
    print(f"\n📊 Relatório do Bot Neural:")
    print(f"   - Uso Neural: {report['neural_usage_percentage']:.1f}%")
    print(f"   - Decisões Neurais: {report['neural_decisions']}")
    print(f"   - Decisões Originais: {report['original_decisions']}")
    print(f"   - Tempo Médio: {report['decision_time_avg']:.3f}s")


def example_brain_status():
    """Exemplo de monitoramento do cérebro neural"""
    print("\n🧠 Exemplo - Status do Cérebro Neural")
    print("=" * 50)
    
    # Carregar configuração
    config = load_neural_config()
    
    # Criar cérebro neural
    brain = NeuralBrainCore(config.get('neural_brain', {}))
    
    print("✅ Cérebro Neural criado com sucesso")
    
    # Obter status do cérebro
    status = brain.get_brain_status()
    print(f"\n📊 Status do Cérebro:")
    print(f"   - Estado: {status.get('brain_state', 'unknown')}")
    print(f"   - Decisões Tomadas: {status.get('performance_metrics', {}).get('decisions_made', 0)}")
    print(f"   - Neurônios Ativos: {len(status.get('neuron_status', {}))}")
    
    # Obter resumo dos neurônios
    summary = brain.get_neuron_summary()
    print(f"\n🧬 Resumo dos Neurônios:")
    for neuron, info in summary.items():
        print(f"   - {neuron}: {info.get('status', 'unknown')}")


def create_simulated_game_state():
    """Cria estado simulado do jogo para exemplo"""
    # Esta é uma implementação simplificada
    # Em uso real, seria o estado real do jogo
    return {
        'our_elixir': 8,
        'enemy_elixir_estimate': 6,
        'game_time': time.time(),
        'our_units': [],
        'enemy_units': [
            {
                'name': 'giant',
                'position': (10, 15),
                'hp': 0.8,
                'confidence': 0.9,
                'is_enemy': True
            }
        ],
        'available_cards': ['giant', 'musketeer', 'cannon'],
        'ready_cards': [0, 1],
        'tower_hp': {
            'our_left': 1.0,
            'our_right': 1.0,
            'enemy_left': 0.8,
            'enemy_right': 0.9
        },
        'recent_plays': [],
        'enemy_predictions': [],
        'game_phase': 'mid',
        'elixir_advantage': 2,
        'threat_level': 0.7,
        'opportunity_level': 0.6
    }


def main():
    """Função principal"""
    print("🚀 Sistema Neural - Exemplos de Uso")
    print("=" * 60)
    
    try:
        # Exemplo 1: Uso básico
        example_basic_usage()
        
        # Exemplo 2: Bot aprimorado
        example_enhanced_bot()
        
        # Exemplo 3: Status do cérebro
        example_brain_status()
        
        print("\n✅ Todos os exemplos executados com sucesso!")
        print("\n💡 Para usar em produção:")
        print("   1. Configure neural_system.enabled = true no config.yaml")
        print("   2. Use NeuralEnhancedBot em vez de Bot")
        print("   3. Monitore performance com get_neural_performance_report()")
        
    except Exception as e:
        logger.error(f"Erro nos exemplos: {e}")
        print(f"\n❌ Erro: {e}")


if __name__ == "__main__":
    main()
