"""
Teste Simples - Sistema Neural
=============================

Este script testa se o sistema neural está funcionando corretamente
de forma mais simples e direta.
"""

import sys
import os
import time
import yaml

def test_basic_imports():
    """Testa imports básicos"""
    print("🧪 Testando Imports Básicos...")
    
    try:
        # Adicionar diretório raiz ao path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        sys.path.insert(0, project_root)
        
        print(f"📁 Diretório atual: {current_dir}")
        print(f"📁 Raiz do projeto: {project_root}")
        
        # Testar imports
        from clashroyalebuildabot.neural_systems import NeuralIntegrator, NeuralBrainCore
        print("✅ NeuralIntegrator e NeuralBrainCore importados com sucesso")
        
        from clashroyalebuildabot.bot.neural_enhanced_bot import NeuralEnhancedBot
        print("✅ NeuralEnhancedBot importado com sucesso")
        
        return True
        
    except ImportError as e:
        print(f"❌ Erro de importação: {e}")
        return False
    except Exception as e:
        print(f"❌ Erro geral: {e}")
        return False

def test_config_loading():
    """Testa carregamento de configuração"""
    print("\n⚙️ Testando Carregamento de Configuração...")
    
    try:
        # Tentar carregar configuração neural
        config_path = os.path.join(os.path.dirname(__file__), 'neural_config.yaml')
        if os.path.exists(config_path):
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            print("✅ Configuração neural carregada com sucesso")
            return True
        else:
            print(f"⚠️ Arquivo de configuração não encontrado: {config_path}")
            return False
            
    except Exception as e:
        print(f"❌ Erro ao carregar configuração: {e}")
        return False

def test_neural_components():
    """Testa componentes neurais"""
    print("\n🧠 Testando Componentes Neurais...")
    
    try:
        # Testar criação de componentes
        from clashroyalebuildabot.neural_systems import NeuralIntegrator, NeuralBrainCore
        
        # Criar integrador
        integrator = NeuralIntegrator()
        print("✅ NeuralIntegrator criado com sucesso")
        
        # Criar cérebro
        brain = NeuralBrainCore()
        print("✅ NeuralBrainCore criado com sucesso")
        
        # Testar métodos básicos
        status = brain.get_brain_status()
        print("✅ Status do cérebro obtido com sucesso")
        
        summary = brain.get_neuron_summary()
        print("✅ Resumo dos neurônios obtido com sucesso")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro nos componentes neurais: {e}")
        return False

def test_enhanced_bot():
    """Testa bot aprimorado"""
    print("\n🤖 Testando Bot Aprimorado...")
    
    try:
        from clashroyalebuildabot.bot.neural_enhanced_bot import NeuralEnhancedBot
        from clashroyalebuildabot.deck_manager import DeckManager
        
        # Carregar deck
        deck_manager = DeckManager()
        actions = deck_manager.get_deck_actions()
        print("✅ Deck carregado com sucesso")
        
        # Criar bot aprimorado
        config = {'neural_system': {'enabled': True}}
        bot = NeuralEnhancedBot(actions, config)
        print("✅ NeuralEnhancedBot criado com sucesso")
        
        # Testar métodos
        report = bot.get_neural_performance_report()
        print("✅ Relatório de performance obtido com sucesso")
        
        brain_status = bot.get_brain_status()
        print("✅ Status do cérebro do bot obtido com sucesso")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no bot aprimorado: {e}")
        return False

def main():
    """Função principal"""
    print("🚀 Teste Simples - Sistema Neural")
    print("=" * 50)
    
    tests = [
        ("Imports Básicos", test_basic_imports),
        ("Configuração", test_config_loading),
        ("Componentes Neurais", test_neural_components),
        ("Bot Aprimorado", test_enhanced_bot)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n🧪 {test_name}")
        print("-" * 30)
        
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
    print("\n" + "=" * 50)
    print("📊 RESUMO DOS TESTES")
    print("=" * 50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSOU" if result else "❌ FALHOU"
        print(f"{test_name:20} {status}")
    
    print(f"\nTotal: {passed}/{total} testes passaram")
    
    if passed == total:
        print("\n🎉 TODOS OS TESTES PASSARAM!")
        print("💡 Sistema neural está funcionando corretamente!")
        print("\n📋 Próximos passos:")
        print("1. Configure neural_system.enabled = true no config.yaml")
        print("2. Use NeuralEnhancedBot em vez de Bot no main.py")
        print("3. Execute python main.py")
        return True
    else:
        print("\n⚠️ Alguns testes falharam.")
        print("🔧 Verifique os erros acima e corrija os problemas.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
