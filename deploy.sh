#!/usr/bin/env bash
set -e
cd "$(cd "$(dirname "$0")" && pwd)"
echo "1. Прогоняю тесты..."
go test ./...
echo "2. Собираю новый бинарник..."
go build -o gemini-router.new .
mv gemini-router.new gemini-router
echo "3. Перезапускаю роутер на порту 4000..."
pkill gemini-router || true
sleep 0.5
nohup ./gemini-router > router.log 2>&1 &
sleep 1
ss -tlnp | grep 4000
