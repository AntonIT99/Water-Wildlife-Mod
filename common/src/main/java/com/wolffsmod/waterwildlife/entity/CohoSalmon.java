package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Coho salmon, Silberlachs, saumon coho. Spawning males turn red. */
public class CohoSalmon extends WildFish
{
    public CohoSalmon(EntityType<? extends CohoSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COHO_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.coho_salmon.";
    }
}
