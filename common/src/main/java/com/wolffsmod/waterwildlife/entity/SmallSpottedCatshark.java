package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Small-spotted catshark, Kleingefleckter Katzenhai, petite roussette. A small shark that hunts for food on the bottom at night. */
public class SmallSpottedCatshark extends WildFish
{
    public SmallSpottedCatshark(EntityType<? extends SmallSpottedCatshark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SMALL_SPOTTED_CATSHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.small_spotted_catshark.";
    }
}
