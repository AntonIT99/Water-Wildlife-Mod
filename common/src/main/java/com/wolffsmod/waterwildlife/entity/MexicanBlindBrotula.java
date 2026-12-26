package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mexican Blind Brotula, Mexikanische Höhlenbrotula, Brotule aveugle. */
public class MexicanBlindBrotula extends WildFish
{
    public MexicanBlindBrotula(EntityType<? extends MexicanBlindBrotula> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEXICAN_BLIND_BROTULA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mexican_blind_brotula.";
    }
}
