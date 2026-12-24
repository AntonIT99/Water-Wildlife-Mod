package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Eurasian minnow, Elritze, vairon. The fish on which the alarm substance of fish skin was discovered. */
public class EurasianMinnow extends WildFish
{
    public EurasianMinnow(EntityType<? extends EurasianMinnow> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EURASIAN_MINNOW;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.eurasian_minnow.";
    }
}
