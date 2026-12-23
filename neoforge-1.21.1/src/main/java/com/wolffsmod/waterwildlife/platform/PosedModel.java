package com.wolffsmod.waterwildlife.platform;

import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.animation.AnimationState;
import software.bernie.geckolib.model.DefaultedEntityGeoModel;

import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.Entity;

/**
 * A GeckoLib model whose bones its subclass moves itself. GeckoLib's own animation step looks up every bone,
 * controller and keyframe in maps, for each animal and frame, which took as long as drawing a small fish.
 */
public abstract class PosedModel<T extends Entity & GeoEntity> extends DefaultedEntityGeoModel<T>
{
    protected PosedModel(ResourceLocation id)
    {
        super(id);
    }

    /** Sets every bone that ever moves. All animals of a kind share the bones, so they still hold another one's pose. */
    protected abstract void pose(T entity, float partialTick);

    @Override
    public void handleAnimations(T entity, long id, AnimationState<T> state, float partialTick)
    {
        pose(entity, partialTick);
    }
}
