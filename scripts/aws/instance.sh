#!/usr/bin/env bash
# One persistent GPU instance for the team: launched once, stopped when idle, never terminated.
#
#   scripts/aws/instance.sh launch        # create the instance (refuses if one already exists)
#   scripts/aws/instance.sh start|stop    # resume / pause (stopped = no hourly compute charge)
#   scripts/aws/instance.sh status        # state, IP, uptime, and every other instance in the account
#   scripts/aws/instance.sh ssh [cmd]     # SSH in (agent forwarding on, so git over SSH works)
#   scripts/aws/instance.sh push-creds    # copy your temporary SSO credentials to the instance
#   scripts/aws/instance.sh bootstrap     # first-time setup on the instance: repo, venv, data from S3 (BRANCH=feat/x for a branch)
#   scripts/aws/instance.sh upload-data   # local data/raw -> s3://$BUCKET/data/raw (run once per dataset)
#   scripts/aws/instance.sh upload-cache  # local data/cache -> s3://$BUCKET/data/cache (preprocessed NPZ volumes)
#   scripts/aws/instance.sh pull-data     # s3://$BUCKET/data/{raw,cache} -> local data/ (new teammate or machine)
#   scripts/aws/instance.sh pull-outputs  # s3://$BUCKET/outputs -> local outputs/aws, a read-only mirror that
#                                         # sonovision-sync refuses to push (one run: sonovision-sync pull <run>)
#   scripts/aws/instance.sh allow-ip      # allow SSH from your current public IP
#   scripts/aws/instance.sh image         # snapshot the stopped instance into an AMI (launch anywhere: AMI=ami-... launch)
#
# Everything is driven by tags, so teammates with SSO access share the same instance.
set -euo pipefail

export AWS_PROFILE=${AWS_PROFILE:-student-power-user-216241083409}
export AWS_REGION=${AWS_REGION:-us-east-2}
NAME=${NAME:-sonovision-gpu}
TYPE=${TYPE:-g5.2xlarge}
FALLBACK_TYPES=${FALLBACK_TYPES:-"g6.2xlarge g4dn.2xlarge"}  # tried per zone if TYPE has no capacity
KEY=${KEY:-sonovision-team}
PEM=${PEM:-$HOME/.ssh/sonovision-team.pem}
BUCKET=${BUCKET:-sonovision-capstone-216241083409}
DISK_GB=${DISK_GB:-200}
SG_NAME=${SG_NAME:-sonovision-ssh}
AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
HERE="$(cd "$(dirname "$0")/../.." && pwd)"

die() { echo "error: $*" >&2; exit 1; }

instance_id() {
  aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].InstanceId' --output text
}

require_instance() {
  ID=$(instance_id)
  [ -n "$ID" ] && [ "$ID" != "None" ] || die "no instance named $NAME; run: $0 launch"
}

public_ip() {
  aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
}

my_ip() { curl -s https://checkip.amazonaws.com | tr -d '[:space:]'; }

security_group() {
  local sg
  sg=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
       --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
  if [ -z "$sg" ] || [ "$sg" = "None" ]; then
    local vpc
    vpc=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
    sg=$(aws ec2 create-security-group --group-name "$SG_NAME" --description "SonoVision SSH" \
         --vpc-id "$vpc" --query GroupId --output text)
  fi
  echo "$sg"
}

allow_ip() {
  local sg ip
  sg=$(security_group); ip=$(my_ip)
  aws ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$ip/32" >/dev/null 2>&1 \
    && echo "allowed SSH from $ip" || echo "SSH from $ip already allowed"
}

wait_ssh() {
  local ip=$1 i
  for i in $(seq 1 40); do
    ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -i "$PEM" "ubuntu@$ip" true 2>/dev/null && return 0
    sleep 10
  done
  die "instance did not accept SSH"
}

case "${1:-}" in
  launch)
    [ -f "$PEM" ] || die "missing $PEM (create key pair $KEY first)"
    existing=$(instance_id)
    [ -z "$existing" ] || [ "$existing" = "None" ] || die "instance $existing already exists; use start"
    ami=${AMI:-$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)}
    sg=$(security_group); allow_ip
    vpc=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
    subnets=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$vpc" --query 'Subnets[].SubnetId' --output text)
    ID=""
    for type in $TYPE $FALLBACK_TYPES; do
      for subnet in $subnets; do
        zone=$(aws ec2 describe-subnets --subnet-ids "$subnet" --query 'Subnets[0].AvailabilityZone' --output text)
        echo "trying $type in $zone"
        if ID=$(aws ec2 run-instances --image-id "$ami" --instance-type "$type" --key-name "$KEY" \
          --subnet-id "$subnet" --security-group-ids "$sg" --instance-initiated-shutdown-behavior stop \
          --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$DISK_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":false}}]" \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=Project,Value=sonovision}]" \
                               "ResourceType=volume,Tags=[{Key=Name,Value=$NAME-root},{Key=Project,Value=sonovision}]" \
          --query 'Instances[0].InstanceId' --output text 2>/tmp/sonovision-launch-err.$$); then
          echo "launched $type in $zone: $ID (${DISK_GB} GB root)"; break 2
        fi
        grep -q "InsufficientInstanceCapacity" /tmp/sonovision-launch-err.$$ || { cat /tmp/sonovision-launch-err.$$; rm -f /tmp/sonovision-launch-err.$$; exit 1; }
        ID=""
      done
    done
    rm -f /tmp/sonovision-launch-err.$$
    [ -n "$ID" ] || die "no capacity for $TYPE $FALLBACK_TYPES in any zone right now; retry later"
    aws ec2 wait instance-running --instance-ids "$ID"
    ip=$(public_ip); echo "running at $ip; waiting for SSH"; wait_ssh "$ip"
    echo "ready. next: $0 push-creds && $0 bootstrap"
    ;;
  start)
    require_instance; aws ec2 start-instances --instance-ids "$ID" >/dev/null
    aws ec2 wait instance-running --instance-ids "$ID"; ip=$(public_ip); wait_ssh "$ip"; echo "running at $ip"
    ;;
  stop)
    require_instance; aws ec2 stop-instances --instance-ids "$ID" >/dev/null
    aws ec2 wait instance-stopped --instance-ids "$ID"; echo "stopped (no compute charge; root volume kept)"
    ;;
  status)
    ID=$(instance_id)
    if [ -n "$ID" ] && [ "$ID" != "None" ]; then
      aws ec2 describe-instances --instance-ids "$ID" \
        --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,PublicIpAddress,LaunchTime]' --output text
    else
      echo "no $NAME instance"
    fi
    echo "--- every non-terminated instance in $AWS_REGION (others may be teammates' or other projects') ---"
    aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
      --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime,Tags[?Key==`Name`].Value|[0]]' --output text
    ;;
  ssh)
    require_instance; shift; ip=$(public_ip)
    exec ssh -A -i "$PEM" -o StrictHostKeyChecking=accept-new "ubuntu@$ip" "$@"
    ;;
  push-creds)
    require_instance; ip=$(public_ip)
    credentials_file=$(umask 077; mktemp "${TMPDIR:-/tmp}/sonovision-aws-env.XXXXXX")
    trap 'rm -f -- "$credentials_file"' EXIT
    aws configure export-credentials --format env > "$credentials_file" 2>/dev/null \
      || die "could not export credentials; run: aws sso login --profile $AWS_PROFILE"
    { echo "[default]"; sed -n 's/^export AWS_ACCESS_KEY_ID=/aws_access_key_id=/p;s/^export AWS_SECRET_ACCESS_KEY=/aws_secret_access_key=/p;s/^export AWS_SESSION_TOKEN=/aws_session_token=/p' "$credentials_file"; } \
      | ssh -i "$PEM" "ubuntu@$ip" 'mkdir -p ~/.aws && umask 077 && cat > ~/.aws/credentials && printf "[default]\nregion = '"$AWS_REGION"'\n" > ~/.aws/config'
    echo "temporary credentials copied (they expire with your SSO session; re-run next session)"
    ;;
  bootstrap)
    require_instance; ip=$(public_ip)
    scp -i "$PEM" "$HERE/scripts/aws/remote_setup.sh" "ubuntu@$ip:/tmp/remote_setup.sh"
    ssh -A -i "$PEM" "ubuntu@$ip" "BUCKET=$BUCKET BRANCH=${BRANCH:-main} bash /tmp/remote_setup.sh"
    ;;
  upload-data)
    aws s3 sync "$HERE/../data/raw" "s3://$BUCKET/data/raw" --exclude "*/part_*" --exclude "*.log"
    ;;
  upload-cache)
    aws s3 sync "$HERE/../data/cache" "s3://$BUCKET/data/cache" --exclude "*.tmp"
    ;;
  pull-data)
    mkdir -p "$HERE/../data/raw" "$HERE/../data/cache"
    aws s3 sync "s3://$BUCKET/data/raw" "$HERE/../data/raw"
    aws s3 sync "s3://$BUCKET/data/cache" "$HERE/../data/cache"
    ;;
  pull-outputs)
    mkdir -p "$HERE/outputs/aws"; aws s3 sync "s3://$BUCKET/outputs" "$HERE/outputs/aws"
    ;;
  allow-ip) allow_ip ;;
  image)
    require_instance
    state=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text)
    [ "$state" = "stopped" ] || die "stop the instance first so the image is consistent"
    image=$(aws ec2 create-image --instance-id "$ID" --name "$NAME-$(date +%Y%m%d-%H%M)" \
      --description "SonoVision bootstrapped environment and data" \
      --tag-specifications "ResourceType=image,Tags=[{Key=Project,Value=sonovision}]" "ResourceType=snapshot,Tags=[{Key=Project,Value=sonovision}]" \
      --query ImageId --output text)
    echo "creating $image (takes a few minutes). Launch it in whichever zone has capacity with:"
    echo "  AMI=$image NAME=$NAME-2 $0 launch"
    ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
