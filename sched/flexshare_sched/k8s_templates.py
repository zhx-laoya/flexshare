# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# K8s 模板函数

def owner_reference_template(namespace, name, uid, kind="AdaptDLJob",
                             api="adaptdl.petuum.com/v1"):
    """创建 ownerReferences 模板"""
    return [{
        "apiVersion": api,
        "controller": True,
        "blockOwnerDeletion": True,
        "kind": kind,
        "name": name,
        "uid": uid
    }]
