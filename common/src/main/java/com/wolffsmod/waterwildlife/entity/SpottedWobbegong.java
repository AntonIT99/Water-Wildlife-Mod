package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted wobbegong, Gefleckter Wobbegong, requin-tapis tacheté. A carpet shark that waits for fish on the bottom. */
public class SpottedWobbegong extends WildFish
{
    public SpottedWobbegong(EntityType<? extends SpottedWobbegong> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_WOBBEGONG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_wobbegong.";
    }
}
