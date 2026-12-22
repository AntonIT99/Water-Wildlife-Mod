package com.wolffsmod.waterwildlife.client.mesh;

import software.bernie.geckolib.cache.object.BakedGeoModel;
import software.bernie.geckolib.cache.object.GeoBone;
import software.bernie.geckolib.cache.object.GeoCube;
import software.bernie.geckolib.loading.json.raw.Cube;
import software.bernie.geckolib.loading.json.raw.ModelProperties;
import software.bernie.geckolib.loading.json.raw.PolyMesh;
import software.bernie.geckolib.loading.object.BakedModelFactory;
import software.bernie.geckolib.loading.object.BoneStructure;
import software.bernie.geckolib.loading.object.GeometryTree;

/**
 * Gives this mod's GeckoLib models free-form meshes beside their cubes.
 *
 * <p>
 * GeckoLib reads the {@code poly_mesh} of a bone and then ignores it. This factory, registered for
 * our namespace only, lets the default one build the model and adds each mesh to its bone. From
 * there a mesh is drawn, animated and shaded like any cube, with no renderer of our own.
 */
public final class MeshModelFactory implements BakedModelFactory
{
    @Override
    public BakedGeoModel constructGeoModel(GeometryTree tree)
    {
        BakedGeoModel model = DEFAULT_FACTORY.constructGeoModel(tree);
        for (GeoBone bone : model.topLevelBones())
            addMeshes(tree.topLevelBones().get(bone.getName()), bone, tree.properties());
        return model;
    }

    @Override
    public GeoBone constructBone(BoneStructure structure, ModelProperties properties, GeoBone parent)
    {
        GeoBone bone = DEFAULT_FACTORY.constructBone(structure, properties, parent);
        addMeshes(structure, bone, properties);
        return bone;
    }

    @Override
    public GeoCube constructCube(Cube cube, ModelProperties properties, GeoBone bone)
    {
        return DEFAULT_FACTORY.constructCube(cube, properties, bone);
    }

    private static void addMeshes(BoneStructure structure, GeoBone bone, ModelProperties properties)
    {
        PolyMesh mesh = structure.self().polyMesh();
        if (mesh != null)
            bone.getCubes().add(MeshBaker.bake(mesh, properties.textureWidth(), properties.textureHeight()));
        for (GeoBone child : bone.getChildBones())
            addMeshes(structure.children().get(child.getName()), child, properties);
    }
}
