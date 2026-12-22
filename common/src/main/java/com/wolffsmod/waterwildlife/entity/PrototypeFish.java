package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.platform.AnimatedWaterAnimal;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.level.Level;

/**
 * Development only: a perch-like stand-in that exercises registration, GeckoLib animation, mesh
 * geometry and high-resolution textures on both versions. Remove it once the first species exists.
 */
public class PrototypeFish extends AnimatedWaterAnimal
{
    public PrototypeFish(EntityType<? extends PrototypeFish> type, Level level)
    {
        super(type, level);
    }

    public static AttributeSupplier.Builder createAttributes()
    {
        return Mob.createMobAttributes().add(Attributes.MAX_HEALTH, 2.0);
    }

    @Override
    protected String loopingAnimation()
    {
        return "animation.prototype_fish.swim";
    }
}
