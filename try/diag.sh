curl -fsSL -o /tmp/real "$1"; sudo useradd -m -s /bin/bash pairs; sudo mkdir -p /srv/b; sudo install -m755 /tmp/real /srv/b/cozy
echo "== own user"; ( cd ~; time timeout 40 /srv/b/cozy new ~/first --unencrypted --no-open < /dev/null ); echo "rc $?"
echo "== su"; sudo su - pairs -c 'cd ~; time timeout 40 /srv/b/cozy new ~/first --unencrypted --no-open < /dev/null'; echo "rc $?"
sudo sh -c 'for u in /home/runner /home/pairs; do f=$u/.cozy/run/calcifer.lock.holder; ls -la $u/.cozy/run; a=$(jq -r .address $f); t=$(jq -r .token $f); echo "$u $a"; ss -ltnp | grep "${a##*:}"; curl -sS -m 8 -o /dev/null -w "status %{http_code} %{time_total}\n" -H "Authorization: Bearer $t" http://$a/v1/status; done'
env | grep -i proxy; ps -eo user,pid,args | grep -i '[c]ozy\|[c]alcifer\|[e]ngine' | cut -c1-150; sudo su - pairs -c 'env' | cut -c1-120
