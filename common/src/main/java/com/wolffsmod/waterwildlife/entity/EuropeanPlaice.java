package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European plaice, Scholle, plie. A flatfish that lies on its left side, on sand. */
public class EuropeanPlaice extends WildFish
{
    public EuropeanPlaice(EntityType<? extends EuropeanPlaice> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_PLAICE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_plaice.";
    }
}
