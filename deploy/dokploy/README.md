# Демо REHAB26 в Dokploy

Один контейнер отдаёт веб-интерфейс и Python API на порту `8000`. MediaPipe Full обрабатывает видео в браузере телефона. Во время сборки Docker загружает Full и MediaPipe Tasks Vision 0.10.21 с проверкой SHA-256. Веса классификатора берутся из исходников. История попыток хранится в памяти процесса.

## Настройки приложения

1. Создайте **Application**. В **Environment** задайте `REHAB26_PUBLIC_ORIGIN=https://squat.example.com`, подставив домен приложения. Оставьте одну реплику, чтобы все запросы сессии попадали в один процесс.
2. Направьте DNS-запись домена на VPS. В **Domains** укажите домен, путь `/`, **Container Port** `8000` и включите **HTTPS** с сертификатом **Let's Encrypt**. Traefik принимает HTTPS и проксирует запросы к контейнеру по HTTP. [Документация доменов](https://docs.dokploy.com/docs/core/domains)
3. Выберите источник ниже. В обоих случаях **Build Type** — **Dockerfile**, **Docker Context Path** — `.`. [Настройки сборки](https://docs.dokploy.com/docs/core/applications/build-type)

## Сборка из GitHub

В **General → Provider** выберите **GitHub**, подключите репозиторий и выберите ветку с кодом демо. Оставьте корень репозитория в качестве **Build Path**, а в **Dockerfile Path** укажите `deploy/dokploy/Dockerfile`. Сохраните настройки и нажмите **Deploy**. [Подключение GitHub](https://docs.dokploy.com/docs/core/providers)

Dokploy получает исходники выбранной ветки. В образ копируются только файлы веб-интерфейса, потокового сервера и классификатор. Файлы MediaPipe скачиваются при сборке, поэтому их можно хранить вне Git.

## Загрузка ZIP

Укажите `Dockerfile` в **Dockerfile Path** и сохраните настройки сборки и окружения. В **General → Provider** выберите **Drop** и загрузите `rehab26-live-dokploy.zip`. Загрузка запустит сборку. [Загрузка ZIP](https://docs.dokploy.com/docs/core/providers)

## Проверка через Docker

Распакуйте ZIP и выполните команды из папки с файлом Dockerfile.

```bash
docker build -t rehab26-live .
docker run --rm -p 127.0.0.1:8080:8000 \
  -e REHAB26_PUBLIC_ORIGIN=http://127.0.0.1:8080 rehab26-live
```

Для проверки камеры на компьютере откройте `http://127.0.0.1:8080`. Сборка загружает базовый образ из Docker Hub, Python-зависимости из PyPI и MediaPipe из npm и Google Cloud Storage.
