package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European bullhead, Groppe, chabot commun. Hides under the stones of cold brooks. */
public class EuropeanBullhead extends WildFish
{
    public EuropeanBullhead(EntityType<? extends EuropeanBullhead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_BULLHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_bullhead.";
    }
}
