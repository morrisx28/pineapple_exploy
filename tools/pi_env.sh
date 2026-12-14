# Shared settings for the tools that reach the Raspberry Pi. Source, don't run.
#
#   PI       ssh target (default pineapple@10.100.4.194)
#   PI_DIR   checkout on the Pi (default ~/rpo_exploy, beside a Pineapple
#            ~/pineapple_exploy on a shared Pi)
#   SSHPASS  set it to use password login through sshpass; key login otherwise.
#            Never write the password into a file in this repo.

PI="${PI:-pineapple@10.100.4.194}"
PI_DIR="${PI_DIR:-rpo_exploy}"
ORT_VERSION="${ORT_VERSION:-1.32.0}"

if [[ -n "${SSHPASS:-}" ]]; then
  SSH=(sshpass -e ssh -o ConnectTimeout=10)
  RSYNC_RSH="sshpass -e ssh -o ConnectTimeout=10"
else
  SSH=(ssh -o ConnectTimeout=10)
  RSYNC_RSH="ssh -o ConnectTimeout=10"
fi
