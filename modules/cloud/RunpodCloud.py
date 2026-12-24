import secrets as pysecrets
import time

from modules.cloud.LinuxCloud import LinuxCloud
from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.CloudAction import CloudAction

import runpod


class RunpodCloud(LinuxCloud):
    def __init__(self, config: TrainConfig):
        super().__init__(config)

        runpod.api_key=config.secrets.cloud.api_key

    def __get_host_port(self):
        secrets=self.config.secrets.cloud
        resumed=False
        while True:
            if (pod:=runpod.get_pod(secrets.id)) is None and not resumed:
                raise ValueError(f"Runpod {secrets.id} does not exist")
            if pod and pod.get('status',pod.get('desiredStatus')) == "EXITED":
                self._start()
                #In edge cases runpod returns incorrect information for resumed pods:
                #The pod id seems to disappear for a while, and on recently stopped pods the old public IP and port is still being reported
                #Therefore, on resumed pods, iterate until there is a successful connection
                resumed=True
            elif pod and (ssh:=pod.get('ssh')) is not None and (direct:=ssh.get('direct')) is not None:
                secrets.host=direct['host']
                secrets.port=str(direct['port'])
                if resumed:
                    try:
                        super()._connect()
                    except Exception:
                        continue
                return
            elif pod and (runtime:=pod.get('runtime')) is not None and 'ports' in runtime and runtime['ports'] is not None:
                for port in runtime['ports']:
                    if port.get('isIpPublic') or (port.get('type') == 'tcp' and port.get('private') == 22):
                        secrets.host=port['ip']
                        secrets.port=str(port.get('publicPort') or port.get('public'))
                        if resumed:
                            try:
                                super()._connect()
                            except Exception:
                                continue
                        return
            if secrets.id == "":
                print("waiting for public IP...")
            else:
                print(f"waiting for public IP... Status: https://www.runpod.io/console/pods?id={secrets.id}")
            time.sleep(5)


    def deploy(self):
        secrets=self.config.secrets.cloud
        if secrets.id == "":
            if not self.config.cloud.gpu_type:
                raise ValueError("Select a GPU type before deploying")
            self._create()
        self.__get_host_port()

    def _connect(self):
        config=self.config.cloud
        secrets=self.config.secrets.cloud

        pod=None
        if secrets.id != "":
            pod=runpod.get_pod(secrets.id)
            if pod is None:
                raise ValueError(f"Runpod {secrets.id} does not exist")
        elif config.create:
            self._create()
            pod=runpod.get_pod(secrets.id)
            if pod is None:
                raise ValueError("Could not create cloud")

        if pod is not None:
            self.__get_host_port()
        super()._connect()

    def _create(self):
        config=self.config.cloud
        secrets=self.config.secrets.cloud

        pod=runpod.create_pod(
            name=config.name,
            image_name="hameerabbasi/ot:preview-2",
            template_id="1a33vbssq9",
            gpu_type_id=config.gpu_type,
            cloud_type="ALL",
            volume_in_gb=config.volume_size if config.volume_size > 0 else 0,
            container_disk_in_gb=20 if config.volume_size > 0 else 100,
            volume_mount_path="/workspace" if config.volume_size > 0 else None,
            env={"JUPYTER_PASSWORD": pysecrets.token_urlsafe(16)},
        )
        secrets.id=pod['id']

    def delete(self):
        runpod.terminate_pod(self.config.secrets.cloud.id)

    def stop(self):
        runpod.stop_pod(self.config.secrets.cloud.id)

    def _start(self):
        runpod.resume_pod(self.config.secrets.cloud.id)

    def _get_action_cmd(self,action : CloudAction):
        if action == CloudAction.STOP:
            return "source /etc/rp_environment && runpodctl stop pod $RUNPOD_POD_ID"
        elif action == CloudAction.DELETE:
            return "source /etc/rp_environment && runpodctl remove pod $RUNPOD_POD_ID"
        else:
            return ":"
