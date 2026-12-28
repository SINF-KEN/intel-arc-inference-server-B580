# GuC firmware

This page covers the graphics firmware the cards need, how to check its version and how to update it.

| card | GuC firmware | file in `/lib/firmware/xe/` | Linux kernel |
|---|---|---|---|
| Arc Pro B70, B65 and B60, one card | any version | `bmg_guc_70.bin` | with the `xe` driver |
| Arc Pro B70, B65 and B60, one model over two cards (`--parallel tp`) | 70.83.0 or newer | `bmg_guc_70.bin` | 7.4 or newer |
| Intel D270 | 70.86.0, or 70.83.0 at least | `cri_guc_70.bin` | 7.5 or newer |

## What the GuC is

The GuC (graphics micro-controller) is a small processor on the card with its own firmware. The `xe` kernel driver
does not hand work to the card's engines itself: it sends messages to the GuC, which schedules the work, handles
priorities and resets engines that hang.

The kernel loads the firmware at boot from `/lib/firmware/xe/bmg_guc_70.bin.zst`, which comes from the distribution's
`linux-firmware` package. It is separate from the kernel: a new kernel runs the GuC version the distribution ships.

## Symptoms of an older version on two cards

The kernel log shows a job timeout and a reset:

```
xe 0000:05:00.0: [drm] Tile0: GT0: Check job timeout: seqno=..., guc_id=0, not started
xe 0000:05:00.0: [drm] Tile0: GT0: reset queued from guc_exec_queue_timedout_job [xe]
```

and the engine stops with `FATAL: ZE_RESULT_ERROR_DEVICE_LOST in ...: the driver reset card 1 (PCI 0000:05:00.0)`. The
server ends every request with that error first, then exits with code 1, within 10 s. Update the firmware, then start it
again; if a card is not found, reboot the machine.

## Check the version

```sh
sudo journalctl -k -b | grep "GuC firmware"
```

prints a line per card and engine group, for example
`Using GuC firmware from xe/bmg_guc_70.bin version 70.83.0`

`b70-serve` checks the version at startup and prints a warning for a card below it.

## Update it

Keep a copy of the current file, fetch the newest one from linux-firmware, compress it the way the kernel expects,
put it in place, rebuild the initramfs (the `xe` driver can load from it at boot) and reboot:

```sh
sudo cp /lib/firmware/xe/bmg_guc_70.bin.zst ~/bmg_guc_70.bin.zst.old
curl -L -o /tmp/bmg_guc_70.bin https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/xe/bmg_guc_70.bin
zstd -19 -f /tmp/bmg_guc_70.bin -o /tmp/bmg_guc_70.bin.zst
sudo cp /tmp/bmg_guc_70.bin.zst /lib/firmware/xe/bmg_guc_70.bin.zst
sudo update-initramfs -u
sudo reboot
```

After the reboot, check the version again. On distributions without `update-initramfs` (Fedora, Arch), rebuild the
initramfs with `sudo dracut -f` or `sudo mkinitcpio -P`

A distribution `linux-firmware` update writes its own file over this one: check the version after such an update.
For a D270 the steps are the same with `cri_guc_70.bin` in place of `bmg_guc_70.bin`.

To go back, copy `~/bmg_guc_70.bin.zst.old` to `/lib/firmware/xe/bmg_guc_70.bin.zst`, rebuild the initramfs and
reboot.

The Docker image uses the host's kernel and firmware, so the update is made on the host.
