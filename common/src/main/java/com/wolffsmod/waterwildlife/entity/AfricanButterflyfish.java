package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** African butterflyfish, Schmetterlingsfisch, poisson-papillon africain. Hangs below the surface with spread wings. */
public class AfricanButterflyfish extends WildFish
{
    public AfricanButterflyfish(EntityType<? extends AfricanButterflyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AFRICAN_BUTTERFLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.african_butterflyfish.";
    }
}
