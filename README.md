# 🤖 Marketing Multi-Agent System with Adaptive Memory

> A comprehensive AI-powered marketing automation system featuring three specialized agents that collaborate through advanced memory capabilities and structured communication protocols.

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Gemini API](https://img.shields.io/badge/powered%20by-Gemini%20API-yellow.svg)](https://ai.google.dev/)

---

## 🌟 Overview

This system implements **three specialized AI agents** that work together to automate marketing processes:

- **🎯 Lead Triage Agent** - AI-powered lead qualification and scoring
- **💬 Engagement Agent** - Personalized outreach orchestration 
- **📊 Campaign Optimization Agent** - Performance monitoring and optimization

### Key Features

✨ **Multi-Layer Memory System** - Short-term, long-term, episodic, and semantic memory  
🔄 **Agent Collaboration** - Structured inter-agent communication with priority queues  
📈 **Continuous Learning** - Episodic memory captures successful patterns  
🛡️ **Fault Tolerance** - Comprehensive error handling and retry mechanisms  
🎨 **A/B Testing** - Built-in variant testing and optimization  
📊 **18 Synthetic Datasets** - Comprehensive marketing data for training and testing  

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+**
- **Gemini API Key** ([Get yours here](https://ai.google.dev/))

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Aadik1ng/Marketing-Multi-Agent-System.git
   cd Marketing-Multi-Agent-System
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   # Create .env file
   echo "GEMINI_API_KEY=your_api_key_here" > .env
   echo "DATASET_PATH=D:\A2A\dataset" >> .env
   echo "LOG_LEVEL=INFO" >> .env
   ```

4. **Run the system**
   ```bash
   python main.py
   ```

---

## 🏗️ System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Lead Triage    │    │   Engagement    │    │   Campaign      │
│     Agent       │───▶│     Agent       │───▶│  Optimization   │
│                 │    │                 │    │     Agent       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │   Memory System         │
                    │  ┌─────────────────┐   │
                    │  │ Short-term      │   │
                    │  │ Long-term       │   │
                    │  │ Episodic        │   │
                    │  │ Semantic        │   │
                    │  └─────────────────┘   │
                    └─────────────────────────┘
```

### 🧠 Agent Capabilities

#### 🎯 Lead Triage Agent
- **ML-Powered Scoring** - RandomForest + Rule-based + Gemini AI
- **Multi-Dimensional Analysis** - Demographics, behavior, engagement patterns
- **Output**: Lead score (0-100), category, confidence metrics, next actions

#### 💬 Engagement Agent  
- **Personalized Outreach** - Leverages semantic knowledge graph
- **Multi-Channel Sequencing** - Email, social, phone coordination
- **A/B Testing Integration** - Dynamic variant selection and optimization

#### 📊 Campaign Optimization Agent
- **Performance Analytics** - Statistical analysis with anomaly detection
- **Predictive Modeling** - Trend analysis and budget optimization
- **Auto-Escalation** - Human handoff protocols for critical issues

---

## 📁 Project Structure

```
Marketing-Multi-Agent-System/
├── 🤖 agents/                 # AI Agent Implementations
│   ├── base_agent.py         # Abstract base class
│   ├── lead_triage_agent.py  # Lead qualification & scoring
│   ├── engagement_agent.py   # Personalized outreach
│   └── campaign_optimization_agent.py
├── 🧠 memory/                 # Adaptive Memory Systems
│   └── memory_system.py      # Multi-layer memory implementation
├── 📡 communication/          # Inter-Agent Communication
│   └── orchestrator.py       # Message routing & coordination
├── 🛠️ utils/                  # Core Utilities
│   ├── data_loader.py        # Dataset processing
│   └── gemini_client.py      # Gemini API integration
├── ⚙️ config.py               # System configuration
├── 🚀 main.py                # System entry point
├── 📋 requirements.txt        # Python dependencies
└── 📊 dataset/               # 18 synthetic marketing datasets
```

---

## 💾 Data Architecture

The system operates on **18 synthetic marketing datasets** spanning May-August 2025:

### 📊 Core Marketing Data
- **`leads.csv`** - Lead records with demographic/firmographic data
- **`campaigns.csv`** - Campaign metadata and targeting parameters
- **`interactions.csv`** - Multi-channel engagement logs
- **`conversions.csv`** - Conversion outcomes and attribution data

### 🧠 Agent Intelligence Data  
- **`memory_*.csv`** - Multi-layer memory artifacts
- **`semantic_kg_triples.csv`** - Domain knowledge graph
- **`agent_actions.csv`** - Agent decision logs for learning
- **`ab_variants.csv`** - A/B testing creative variants

### 📈 System Monitoring Data
- **`mcp_*.csv`** - Model Context Protocol logs
- **`transport_*.csv`** - Communication transport metrics
- **`security_auth_events.csv`** - Authentication and security events

---

## 🔧 Usage Examples

### Basic System Test
```bash
# Run system health check
python -c "from main import create_marketing_system; import asyncio; asyncio.run(create_marketing_system())"
```

### Individual Agent Testing
```bash
# Test Lead Triage Agent
python -m agents.lead_triage_agent

# Test Engagement Agent  
python -m agents.engagement_agent

# Test Campaign Optimization Agent
python -m agents.campaign_optimization_agent
```

### Data Validation
```bash
# Test data loading
python -c "from utils.data_loader import DataLoader; dl = DataLoader(); print(dl.get_leads_data().head())"

# Test Gemini client
python -c "from utils.gemini_client import GeminiClient; gc = GeminiClient(); print('Gemini client initialized')"
```

---

## 🔄 Agent Collaboration Workflow

```mermaid
graph LR
    A[Lead Input] --> B[Triage Agent]
    B --> C{Qualified?}
    C -->|Yes| D[Engagement Agent]
    C -->|No| E[Nurture Queue]
    D --> F[Personalized Outreach]
    F --> G[Campaign Optimizer]
    G --> H[Performance Analysis]
    H --> I{Optimize?}
    I -->|Yes| J[Strategy Adjustment]
    I -->|No| K[Continue Monitoring]
    J --> D
```

### 📝 Communication Protocol
- **JSON-RPC 2.0** compatible message format
- **Priority Queuing** (Critical/High/Medium/Low)
- **Automatic Retry** with exponential backoff
- **Context Preservation** across agent handoffs

---

## 🎛️ Configuration

### Environment Variables
```env
GEMINI_API_KEY=your_api_key_here    # Required: Gemini API access
DATASET_PATH=./dataset              # Path to marketing datasets  
LOG_LEVEL=INFO                      # Logging level (DEBUG/INFO/WARNING/ERROR)
BATCH_SIZE=10                       # Lead processing batch size
MEMORY_CONSOLIDATION_INTERVAL=3600  # Memory cleanup interval (seconds)
```

### System Configuration
Edit `config.py` to customize:
- **Agent Parameters** - Scoring thresholds, retry limits
- **Memory Settings** - Retention policies, consolidation rules  
- **Communication** - Message timeouts, priority levels
- **Performance** - Batch sizes, concurrent processing limits

---

## 🧪 Testing & Validation

### System Health Checks
```bash
# Full system validation
python main.py --validate

# Memory system test
python -c "from memory.memory_system import AdaptiveMemorySystem; ams = AdaptiveMemorySystem(); print('Memory system OK')"

# Communication test
python -c "from communication.orchestrator import CommunicationOrchestrator; co = CommunicationOrchestrator(); print('Communication OK')"
```

### Performance Metrics
The system tracks:
- **📊 Lead Processing Rate** - Leads processed per minute
- **🎯 Conversion Attribution** - End-to-end conversion tracking  
- **⚡ Response Times** - Agent processing and communication latency
- **🧠 Memory Utilization** - Memory layer usage and efficiency

---

## 🔮 Extending the System

### Adding New Agents
1. **Inherit from BaseAgent**
   ```python
   from agents.base_agent import BaseAgent
   
   class MyCustomAgent(BaseAgent):
       async def process_lead(self, lead_data):
           # Your implementation here
           pass
   ```

2. **Register with Orchestrator**
   ```python
   # In main.py
   orchestrator.register_agent(AgentType.CUSTOM, MyCustomAgent())
   ```

3. **Define Communication Protocols**
   ```python
   await self.send_message(
       dest_agent_type=AgentType.CUSTOM,
       message_type=MessageType.PROCESS,
       payload={"action": "custom_action"},
       priority=2
   )
   ```

### Custom Memory Patterns
```python
# Store custom memory
await memory_system.short_term.store("custom_key", custom_data)

# Retrieve and reason  
similar_cases = await memory_system.episodic.find_similar_episodes(scenario)
insights = await memory_system.semantic.reason_about_query(query)
```

---

## 📈 Performance & Scalability

### Optimizations
- **🔄 Async Processing** - Full async/await implementation
- **📦 Batch Operations** - Configurable batch processing for leads
- **🧠 Smart Memory** - Periodic consolidation and cleanup
- **⚡ Priority Queues** - Message prioritization for critical tasks
- **📊 Health Monitoring** - Automatic agent state monitoring

### Scalability Features
- **Horizontal Scaling** - Multiple agent instances per type
- **Load Balancing** - Intelligent message distribution
- **Resource Management** - Memory and CPU usage optimization
- **Fault Recovery** - Automatic failover and recovery mechanisms

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup
```bash
# Clone and setup development environment
git clone https://github.com/Aadik1ng/Marketing-Multi-Agent-System.git
cd Marketing-Multi-Agent-System
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies

# Run tests
python -m pytest tests/

# Code formatting
black .
flake8 .
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Google Gemini API** for powering our AI capabilities
- **Anthropic** for Claude Code development environment  
- **Open Source Community** for the amazing Python ecosystem

---

## 📞 Support

- **📧 Email**: [your-email@domain.com]
- **🐛 Issues**: [GitHub Issues](https://github.com/Aadik1ng/Marketing-Multi-Agent-System/issues)
- **💬 Discussions**: [GitHub Discussions](https://github.com/Aadik1ng/Marketing-Multi-Agent-System/discussions)

---

<div align="center">
  
**⭐ If you find this project helpful, please give it a star! ⭐**

Made with ❤️ by [Aadik1ng](https://github.com/Aadik1ng)

</div>