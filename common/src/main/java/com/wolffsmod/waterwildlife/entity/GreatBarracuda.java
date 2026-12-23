package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Great barracuda, Großer Barrakuda, grand barracuda. Hangs motionless over the reef, then shoots forward. */
public class GreatBarracuda extends WildFish
{
    public GreatBarracuda(EntityType<? extends GreatBarracuda> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREAT_BARRACUDA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.great_barracuda.";
    }
}
