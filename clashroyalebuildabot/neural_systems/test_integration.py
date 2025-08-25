"""
Teste de Integração - Sistema Neural
===================================

Este script testa se o sistema neural está funcionando corretamente
e integrado com o bot original.
"""

import sys
import os
import time
import yaml
from loguru import logger

# Adicionar diretório raiz do projeto ao path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

# Agora tentar importar
try:
    from clashroyalebuildabot.neural_systems import NeuralIntegrator, NeuralBrainCore
    from clashroyalebuildabot.bot.neural_enhanced_bot import NeuralEnhancedBot
    from clashroyalebuildabot.deck_manager import DeckManager
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    print(f"📁 Diretório atual: {current_dir}")
    print(f"📁 Raiz do projeto: {project_root}")
    print(f"📁 Path do Python: {sys.path}")
    sys.exit(1)


def test_neural_integrator():
    """Testa o integrador neural"""
    print("🧪 Testando Neural Integrator...")
    
    try:
        # Carregar configuração
        config = load_config()
        
        # Criar integrador
        integrator = NeuralIntegrator(config)
        
        # Verificar se foi criado corretamente
        assert integrator is not None, "Integrador não foi criado"
        assert hasattr(integrator, 'neural_enabled'), "Integrador não tem atributo neural_enabled"
        
        print("✅ Neural Integrator criado com sucesso")
        
        # Testar relatório de performance
        report = integrator.get_performance_report()
        assert isinstance(report, dict), "Relatório não é um dicionário"
        
        print("✅ Relatório de performance funcionando")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste do Neural Integrator: {e}")
        return False


def test_neural_brain():
    """Testa o cérebro neural"""
    print("🧠 Testando Neural Brain...")
    
    try:
        # Carregar configuração
        config = load_config()
        
        # Criar cérebro
        brain = NeuralBrainCore(config.get('neural_config', {}))
        
        # Verificar se foi criado corretamente
        assert brain is not None, "Cérebro não foi criado"
        assert hasattr(brain, 'get_brain_status'), "Cérebro não tem método get_brain_status"
        
        print("✅ Neural Brain criado com sucesso")
        
        # Testar status do cérebro
        status = brain.get_brain_status()
        assert isinstance(status, dict), "Status não é um dicionário"
        
        print("✅ Status do cérebro funcionando")
        
        # Testar resumo dos neurônios
        summary = brain.get_neuron_summary()
        assert isinstance(summary, dict), "Resumo não é um dicionário"
        
        print("✅ Resumo dos neurônios funcionando")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste do Neural Brain: {e}")
        return False


def test_enhanced_bot():
    """Testa o bot aprimorado"""
    print("🤖 Testando Neural Enhanced Bot...")
    
    try:
        # Carregar configuração
        config = load_config()
        
        # Carregar deck
        deck_manager = DeckManager()
        actions = deck_manager.get_deck_actions()
        
        # Criar bot aprimorado
        bot = NeuralEnhancedBot(actions, config)
        
        # Verificar se foi criado corretamente
        assert bot is not None, "Bot não foi criado"
        assert hasattr(bot, 'neural_enabled'), "Bot não tem atributo neural_enabled"
        assert hasattr(bot, 'get_neural_performance_report'), "Bot não tem método get_neural_performance_report"
        
        print("✅ Neural Enhanced Bot criado com sucesso")
        
        # Testar relatório de performance
        report = bot.get_neural_performance_report()
        assert isinstance(report, dict), "Relatório não é um dicionário"
        
        print("✅ Relatório de performance do bot funcionando")
        
        # Testar status do cérebro
        brain_status = bot.get_brain_status()
        assert isinstance(brain_status, dict), "Status do cérebro não é um dicionário"
        
        print("✅ Status do cérebro do bot funcionando")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste do Neural Enhanced Bot: {e}")
        return False


def test_configuration():
    """Testa a configuração neural"""
    print("⚙️ Testando Configuração Neural...")
    
    try:
        # Carregar configuração
        config = load_config()
        
        # Verificar se configuração foi carregada
        assert config is not None, "Configuração não foi carregada"
        assert isinstance(config, dict), "Configuração não é um dicionário"
        
        # Verificar seções importantes
        neural_system = config.get('neural_system', {})
        assert neural_system is not None, "Seção neural_system não encontrada"
        
        neural_config = neural_system.get('neural_config', {})
        assert neural_config is not None, "Seção neural_config não encontrada"
        
        print("✅ Configuração neural carregada com sucesso")
        
        # Verificar neurônios
        neurons = [
            'temporal_tracking',
            'pattern_learning', 
            'scenario_simulation',
            'tactical_positioning',
            'intelligent_combos',
            'enemy_movement_prediction'
        ]
        
        for neuron in neurons:
            if neuron in neural_config:
                print(f"✅ Neurônio {neuron} configurado")
            else:
                print(f"⚠️ Neurônio {neuron} não configurado")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de configuração: {e}")
        return False


def test_imports():
    """Testa se todos os imports estão funcionando"""
    print("📦 Testando Imports...")
    
    try:
        # Testar imports principais
        from clashroyalebuildabot.neural_systems import (
            NeuralIntegrator, 
            NeuralBrainCore,
            TemporalTrackingNeuron,
            PatternLearningNeuron,
            ScenarioSimulationNeuron,
            TacticalPositioningNeuron,
            IntelligentCombosNeuron,
            EnemyMovementPredictionNeuron
        )
        
        print("✅ Todos os imports principais funcionando")
        
        # Testar imports do bot
        from clashroyalebuildabot.bot.neural_enhanced_bot import NeuralEnhancedBot
        
        print("✅ Import do bot aprimorado funcionando")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro nos imports: {e}")
        return False


def load_config():
    """Carrega configuração neural"""
    try:
        # Tentar carregar configuração específica
        config_path = 'clashroyalebuildabot/neural_systems/neural_config.yaml'
        if os.path.exists(config_path):
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        
        # Fallback para configuração principal
        config_path = 'clashroyalebuildabot/config.yaml'
        if os.path.exists(config_path):
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
                return config.get('neural_system', {})
        
        # Configuração padrão
        return {
            'enabled': True,
            'fallback_to_original': True,
            'neural_config': {}
        }
        
    except Exception as e:
        logger.error(f"Erro ao carregar configuração: {e}")
        return {}


def run_all_tests():
    """Executa todos os testes"""
    print("🚀 Iniciando Testes de Integração - Sistema Neural")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Configuração", test_configuration),
        ("Neural Integrator", test_neural_integrator),
        ("Neural Brain", test_neural_brain),
        ("Enhanced Bot", test_enhanced_bot)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n🧪 {test_name}")
        print("-" * 40)
        
        try:
            result = test_func()
            results.append((test_name, result))
            
            if result:
                print(f"✅ {test_name}: PASSOU")
            else:
                print(f"❌ {test_name}: FALHOU")
                
        except Exception as e:
            print(f"❌ {test_name}: ERRO - {e}")
            results.append((test_name, False))
    
    # Resumo final
    print("\n" + "=" * 60)
    print("📊 RESUMO DOS TESTES")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSOU" if result else "❌ FALHOU"
        print(f"{test_name:20} {status}")
    
    print(f"\nTotal: {passed}/{total} testes passaram")
    
    if passed == total:
        print("🎉 TODOS OS TESTES PASSARAM! Sistema neural pronto para uso!")
        return True
    else:
        print("⚠️ Alguns testes falharam. Verifique os erros acima.")
        return False


def main():
    """Função principal"""
    try:
        success = run_all_tests()
        
        if success:
            print("\n💡 Próximos passos:")
            print("1. Configure neural_system.enabled = true no config.yaml")
            print("2. Use NeuralEnhancedBot em vez de Bot")
            print("3. Execute python main.py")
            print("4. Monitore performance com get_neural_performance_report()")
        else:
            print("\n🔧 Para resolver problemas:")
            print("1. Verifique se todos os arquivos estão no lugar correto")
            print("2. Verifique se as dependências estão instaladas")
            print("3. Verifique os logs para detalhes dos erros")
        
        return success
        
    except Exception as e:
        logger.error(f"Erro geral nos testes: {e}")
        print(f"❌ Erro geral: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
