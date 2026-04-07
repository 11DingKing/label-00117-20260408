#!/bin/bash
# 测试运行脚本

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  运行测试套件${NC}"
echo -e "${GREEN}========================================${NC}"

# 检查 pytest 是否安装
if ! command -v pytest &> /dev/null; then
    echo -e "${YELLOW}安装 pytest...${NC}"
    pip install pytest pytest-cov
fi

# 设置 PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 解析参数
TEST_TYPE=${1:-all}
COVERAGE=${2:-}

case $TEST_TYPE in
    all)
        echo -e "${YELLOW}运行所有测试...${NC}"
        if [ "$COVERAGE" == "--cov" ]; then
            pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing
        else
            pytest tests/ -v
        fi
        ;;
    unit)
        echo -e "${YELLOW}运行单元测试...${NC}"
        pytest tests/ -v -m "not integration"
        ;;
    integration)
        echo -e "${YELLOW}运行集成测试...${NC}"
        pytest tests/test_integration.py -v
        ;;
    data)
        echo -e "${YELLOW}运行数据处理测试...${NC}"
        pytest tests/test_data_processing.py -v
        ;;
    config)
        echo -e "${YELLOW}运行配置测试...${NC}"
        pytest tests/test_trainer_config.py -v
        ;;
    logger)
        echo -e "${YELLOW}运行日志测试...${NC}"
        pytest tests/test_logger.py -v
        ;;
    model)
        echo -e "${YELLOW}运行模型工具测试...${NC}"
        pytest tests/test_model_tools.py -v
        ;;
    *)
        echo -e "${RED}未知的测试类型: $TEST_TYPE${NC}"
        echo "支持的类型: all, unit, integration, data, config, logger, model"
        exit 1
        ;;
esac

echo -e "${GREEN}测试完成!${NC}"
