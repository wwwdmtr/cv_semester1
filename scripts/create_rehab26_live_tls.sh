#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Использование: sh scripts/create_rehab26_live_tls.sh IP-адрес-ноутбука\n' >&2
    exit 2
fi

demo_ip="$1"
if ! printf '%s\n' "$demo_ip" | awk -F. '
    NF == 4 && $0 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$/ {
        if ($1 <= 255 && $2 <= 255 && $3 <= 255 && $4 <= 255) good++
    }
    END { exit !(NR == 1 && good == 1) }
'; then
    printf 'Укажите IPv4-адрес ноутбука.\n' >&2
    exit 2
fi

umask 077
mkdir -p data/processed
tls_dir=$(mktemp -d data/processed/rehab26_live_tls.XXXXXX)
cd "$tls_dir"
trap 'rm -f ca.key ca.pem ca.srl server.csr server.ext' EXIT

openssl genrsa -out ca.key 2048
openssl req -new -x509 -key ca.key -sha256 -days 7 -subj '/CN=REHAB26 Demo Local CA' \
    -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
    -addext 'keyUsage=critical,keyCertSign,cRLSign' -out ca.pem
openssl genrsa -out server.key 2048
openssl req -new -key server.key -subj "/CN=$demo_ip" -out server.csr
cat >server.ext <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=IP:$demo_ip,IP:127.0.0.1,DNS:localhost
EOF
openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial \
    -days 7 -sha256 -extfile server.ext -out server.pem
openssl x509 -in ca.pem -outform DER -out demo-ca.cer

printf '\nНа телефон передайте %s/demo-ca.cer\n' "$tls_dir"
printf 'Запуск из корня репозитория\n'
printf 'python scripts/serve_rehab26_live.py --host %s --port 8443 --cert %s/server.pem --key %s/server.key\n' \
    "$demo_ip" "$tls_dir" "$tls_dir"
printf 'Адрес на телефоне https://%s:8443\n' "$demo_ip"
