package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Wolf Cichlid, Wolfsbuntbarsch, Cichlidé loup. */
public class WolfCichlid extends WildFish
{
    public WolfCichlid(EntityType<? extends WolfCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WOLF_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.wolf_cichlid.";
    }
}
