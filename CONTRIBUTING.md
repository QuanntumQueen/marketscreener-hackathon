# Как предложить изменения в MarketScreener

1. [Создайте fork](https://github.com/killmear/marketscreener-hackathon/fork) в своём аккаунте GitHub. Достаточно ветки main. Если копия уже есть, сначала нажмите Sync fork.
2. На странице своей копии нажмите Code и скопируйте HTTPS-ссылку. Клонируйте именно свою копию. Подставьте имя своего аккаунта вместо YOUR_LOGIN.

~~~sh
git clone https://github.com/YOUR_LOGIN/marketscreener-hackathon.git
cd marketscreener-hackathon
git switch -c improve-dashboard
cd solutions/vladimir/dec20
~~~

3. Правьте интерфейс в dashboard.html и расчёты в dashboard.js. Для изменения интерфейса достаточно Python 3.11 и браузера. Из этой же папки пересоберите автономную страницу со встроенными синтетическими прогнозами.

~~~sh
python build_demo.py --reuse
python -m unittest test_dashboard -v
~~~

4. Откройте получившийся MarketScreener.html в браузере. Проверьте пороги 0%, 60% и 100%, смену интервала и журнал. Для изменений самих моделей потребуется полный запуск по [инструкции](solutions/vladimir/dec20/README.md).
5. Проверьте список файлов. Включайте только изменения своего предложения. Не добавляйте ключи, частные данные, реальные ответы API и файлы весов.

~~~sh
git add dashboard.html dashboard.js MarketScreener.html
git diff --cached --stat
git commit -m "Update dashboard"
git push -u origin improve-dashboard
~~~

6. В GitHub выберите Compare & pull request. В поле **base repository** укажите **killmear/marketscreener-hackathon**, в поле **base** выберите **main**. В head repository выберите свою копию и ветку improve-dashboard. Опишите изменения, способ проверки и приложите снимок экрана для интерфейса.

Команда проверяет предложение и принимает решение о слиянии. Публичный сайт обновляется отдельно из gh-pages. В эту ветку отправлять изменения не нужно.
