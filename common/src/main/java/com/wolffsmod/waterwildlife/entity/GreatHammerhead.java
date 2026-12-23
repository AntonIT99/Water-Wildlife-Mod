package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Great hammerhead, Großer Hammerhai, grand requin-marteau. Swims lying on its side much of the time. */
public class GreatHammerhead extends WildFish
{
    public GreatHammerhead(EntityType<? extends GreatHammerhead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREAT_HAMMERHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.great_hammerhead.";
    }
}
