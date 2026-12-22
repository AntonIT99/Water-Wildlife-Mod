package com.wolffsmod.waterwildlife.client;

import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.model.DefaultedEntityGeoModel;
import software.bernie.geckolib.renderer.GeoEntityRenderer;

import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.Entity;

/** Draws a creature from the geo, animation and texture files named after it. */
public class WildlifeRenderer<T extends Entity & GeoEntity> extends GeoEntityRenderer<T>
{
    public WildlifeRenderer(EntityRendererProvider.Context context, ResourceLocation id)
    {
        super(context, new DefaultedEntityGeoModel<>(id));
    }
}
