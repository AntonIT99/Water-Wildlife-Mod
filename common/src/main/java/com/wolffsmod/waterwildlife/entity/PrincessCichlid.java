package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Princess cichlid, Prinzessin von Burundi, princesse du Burundi. Older young help to raise the next brood. */
public class PrincessCichlid extends WildFish
{
    public PrincessCichlid(EntityType<? extends PrincessCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PRINCESS_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.princess_cichlid.";
    }
}
