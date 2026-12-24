package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tub gurnard, Roter Knurrhahn, grondin perlon. Red with huge blue pectoral fins, walks on fin rays. */
public class TubGurnard extends WildFish
{
    public TubGurnard(EntityType<? extends TubGurnard> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TUB_GURNARD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tub_gurnard.";
    }
}
