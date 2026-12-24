package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Marbled hatchetfish, Marmorierter Beilbauchfisch, poisson-hachette marbré. Leaps from the surface with wing-like fins. */
public class MarbledHatchetfish extends WildFish
{
    public MarbledHatchetfish(EntityType<? extends MarbledHatchetfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MARBLED_HATCHETFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.marbled_hatchetfish.";
    }
}
