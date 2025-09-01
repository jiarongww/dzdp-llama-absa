#!/bin/bash

# Data preparation script for DZDP LLAMA ABSA

set -e

echo "🚀 Preparing data for DZDP LLAMA ABSA..."

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data/sample
mkdir -p outputs/models
mkdir -p outputs/reports

# Check if sample data exists
if [ ! -f "data/sample/reviews.jsonl" ]; then
    echo "📝 Generating sample Chinese restaurant review data..."
    python3 -c "
import json
import random
from datetime import datetime, timedelta

# Sample Chinese restaurant reviews with ABSA annotations
sample_reviews = [
    {
        'restaurant_id': 'rest_001',
        'text': '这家店的菜品真的很不错，味道很棒，环境也很舒适，但是服务态度一般，价格有点贵。',
        'stars': 4,
        'timestamp': '2024-01-15T10:30:00Z',
        'meta': {
            'city': '北京',
            'tags': ['川菜', '聚餐'],
            'user_activity': 15
        },
        'gold': {
            'attributes': [
                {'span': [4, 6], 'label': '菜品'},
                {'span': [16, 18], 'label': '环境'},
                {'span': [25, 27], 'label': '服务'},
                {'span': [32, 34], 'label': '价格'}
            ],
            'sentiments': [
                {'attribute': '菜品', 'polarity': 'pos'},
                {'attribute': '环境', 'polarity': 'pos'},
                {'attribute': '服务', 'polarity': 'neu'},
                {'attribute': '价格', 'polarity': 'neg'}
            ]
        }
    },
    {
        'restaurant_id': 'rest_001',
        'text': '服务员很热情，上菜速度也很快，菜品新鲜，推荐红烧肉，性价比不错。',
        'stars': 5,
        'timestamp': '2024-01-16T14:20:00Z',
        'meta': {
            'city': '北京',
            'tags': ['川菜', '聚餐'],
            'user_activity': 8
        },
        'gold': {
            'attributes': [
                {'span': [0, 2], 'label': '服务'},
                {'span': [8, 10], 'label': '服务'},
                {'span': [15, 17], 'label': '菜品'},
                {'span': [22, 24], 'label': '价格'}
            ],
            'sentiments': [
                {'attribute': '服务', 'polarity': 'pos'},
                {'attribute': '菜品', 'polarity': 'pos'},
                {'attribute': '价格', 'polarity': 'pos'}
            ]
        }
    },
    {
        'restaurant_id': 'rest_002',
        'text': '位置很方便，就在地铁站附近，但是菜品一般，环境比较吵闹，不太适合聊天。',
        'stars': 3,
        'timestamp': '2024-01-17T19:45:00Z',
        'meta': {
            'city': '上海',
            'tags': ['粤菜', '商务'],
            'user_activity': 25
        },
        'gold': {
            'attributes': [
                {'span': [0, 2], 'label': '位置'},
                {'span': [16, 18], 'label': '菜品'},
                {'span': [22, 24], 'label': '环境'}
            ],
            'sentiments': [
                {'attribute': '位置', 'polarity': 'pos'},
                {'attribute': '菜品', 'polarity': 'neu'},
                {'attribute': '环境', 'polarity': 'neg'}
            ]
        }
    },
    {
        'restaurant_id': 'rest_002',
        'text': '这次去感觉菜品质量下降了，服务也没有以前好，价格还涨了，有点失望。',
        'stars': 2,
        'timestamp': '2024-01-18T12:10:00Z',
        'meta': {
            'city': '上海',
            'tags': ['粤菜', '商务'],
            'user_activity': 12
        },
        'gold': {
            'attributes': [
                {'span': [6, 8], 'label': '菜品'},
                {'span': [15, 17], 'label': '服务'},
                {'span': [25, 27], 'label': '价格'}
            ],
            'sentiments': [
                {'attribute': '菜品', 'polarity': 'neg'},
                {'attribute': '服务', 'polarity': 'neg'},
                {'attribute': '价格', 'polarity': 'neg'}
            ]
        }
    },
    {
        'restaurant_id': 'rest_003',
        'text': '环境很优雅，装修很有品味，菜品精致，服务周到，就是价格偏高，适合特殊场合。',
        'stars': 4,
        'timestamp': '2024-01-19T20:30:00Z',
        'meta': {
            'city': '深圳',
            'tags': ['法餐', '约会'],
            'user_activity': 30
        },
        'gold': {
            'attributes': [
                {'span': [0, 2], 'label': '环境'},
                {'span': [10, 12], 'label': '菜品'},
                {'span': [16, 18], 'label': '服务'},
                {'span': [24, 26], 'label': '价格'}
            ],
            'sentiments': [
                {'attribute': '环境', 'polarity': 'pos'},
                {'attribute': '菜品', 'polarity': 'pos'},
                {'attribute': '服务', 'polarity': 'pos'},
                {'attribute': '价格', 'polarity': 'neg'}
            ]
        }
    }
]

# Generate more diverse reviews
additional_reviews = []
restaurants = ['rest_001', 'rest_002', 'rest_003', 'rest_004', 'rest_005']
cities = ['北京', '上海', '深圳', '广州', '杭州']
tags_options = [['川菜', '聚餐'], ['粤菜', '商务'], ['法餐', '约会'], ['火锅', '朋友'], ['日料', '家庭']]

for i in range(20):  # Generate 20 more reviews
    restaurant_id = random.choice(restaurants)
    city = random.choice(cities)
    tags = random.choice(tags_options)
    stars = random.randint(2, 5)
    
    # Simple template-based review generation
    templates = [
        '菜品{food_quality}，服务{service_quality}，环境{env_quality}，价格{price_quality}。',
        '这家店的{aspect1}{quality1}，{aspect2}也{quality2}。',
        '去了这家店，{aspect1}{quality1}，但是{aspect2}{quality2}。'
    ]
    
    qualities = {
        'pos': ['很好', '不错', '很棒', '很满意', '很赞'],
        'neg': ['不好', '很差', '失望', '不满意', '很糟'],
        'neu': ['一般', '还行', '普通', '可以', '中等']
    }
    
    aspects = ['菜品', '服务', '环境', '价格', '位置']
    
    # Generate a simple review
    template = random.choice(templates)
    
    if template == templates[0]:  # Full template
        review_text = template.format(
            food_quality=random.choice(qualities['pos'] if stars >= 4 else qualities['neg'] if stars <= 2 else qualities['neu']),
            service_quality=random.choice(qualities['pos'] if stars >= 4 else qualities['neg'] if stars <= 2 else qualities['neu']),
            env_quality=random.choice(qualities['pos'] if stars >= 4 else qualities['neg'] if stars <= 2 else qualities['neu']),
            price_quality=random.choice(qualities['pos'] if stars >= 4 else qualities['neg'] if stars <= 2 else qualities['neu'])
        )
    else:
        aspect1 = random.choice(aspects)
        aspect2 = random.choice([a for a in aspects if a != aspect1])
        quality1 = random.choice(qualities['pos'] if stars >= 4 else qualities['neg'] if stars <= 2 else qualities['neu'])
        quality2 = random.choice(qualities['pos'] if stars >= 4 else qualities['neg'] if stars <= 2 else qualities['neu'])
        
        review_text = template.format(
            aspect1=aspect1, quality1=quality1,
            aspect2=aspect2, quality2=quality2
        )
    
    # Generate timestamp
    base_date = datetime(2024, 1, 1)
    random_days = random.randint(0, 30)
    timestamp = (base_date + timedelta(days=random_days)).isoformat() + 'Z'
    
    review = {
        'restaurant_id': restaurant_id,
        'text': review_text,
        'stars': stars,
        'timestamp': timestamp,
        'meta': {
            'city': city,
            'tags': tags,
            'user_activity': random.randint(5, 50)
        },
        'gold': {
            'attributes': [],  # Simplified - would need proper annotation
            'sentiments': []
        }
    }
    
    additional_reviews.append(review)

all_reviews = sample_reviews + additional_reviews

# Save to JSONL file
with open('data/sample/reviews.jsonl', 'w', encoding='utf-8') as f:
    for review in all_reviews:
        f.write(json.dumps(review, ensure_ascii=False) + '\n')

print(f'Generated {len(all_reviews)} sample reviews')
"

    echo "✅ Sample data generated"
else
    echo "✅ Sample data already exists"
fi

# Generate data splits if they don't exist
if [ ! -f "data/sample/splits.json" ]; then
    echo "📊 Creating data splits..."
    python3 -c "
import json

# Simple split for sample data
splits = {
    'train': ['rest_001_0001', 'rest_001_0002', 'rest_002_0001', 'rest_003_0001'] + [f'rest_{i:03d}_{j:04d}' for i in range(1, 6) for j in range(1, 4)],
    'valid': ['rest_002_0002', 'rest_004_0001', 'rest_005_0001'],
    'test': ['rest_003_0002', 'rest_004_0002', 'rest_005_0002']
}

with open('data/sample/splits.json', 'w', encoding='utf-8') as f:
    json.dump(splits, f, ensure_ascii=False, indent=2)

print('Data splits created')
"
    echo "✅ Data splits created"
else
    echo "✅ Data splits already exist"
fi

echo "🎉 Data preparation completed!"
echo ""
echo "📋 Summary:"
echo "  • Sample reviews: data/sample/reviews.jsonl"
echo "  • Data splits: data/sample/splits.json"
echo "  • Output directories created"
echo ""
echo "Next steps:"
echo "  • Run training: make train-absa"
echo "  • Or use: python -m src.training.train_absa_lora --config configs/train_lora.yaml"
