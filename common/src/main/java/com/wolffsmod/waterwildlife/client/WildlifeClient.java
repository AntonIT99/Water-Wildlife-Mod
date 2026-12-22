package com.wolffsmod.waterwildlife.client;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.client.mesh.MeshModelFactory;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import software.bernie.geckolib.loading.object.BakedModelFactory;

import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;

/** Client setup that both versions share. */
public final class WildlifeClient
{
    private WildlifeClient()
    {}

    /** Must run before the first resource load, so during mod construction. */
    public static void initialize()
    {
        BakedModelFactory.register(WaterWildlife.MOD_ID, new MeshModelFactory());
    }

    public static void registerRenderers(RendererSink sink)
    {
        if (WildlifeEntities.PROTOTYPE_FISH != null)
            sink.register(WildlifeEntities.PROTOTYPE_FISH.get(), context -> new WildlifeRenderer<>(context, WaterWildlife.id("prototype_fish")));
    }

    /** The shape of both loaders' renderer registration. */
    @FunctionalInterface
    public interface RendererSink
    {
        <T extends Entity> void register(EntityType<? extends T> type, EntityRendererProvider<T> renderer);
    }
}
