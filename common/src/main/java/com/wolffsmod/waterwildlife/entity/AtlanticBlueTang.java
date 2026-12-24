package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic blue tang, Blauer Doktorfisch, chirurgien bayolle. Troops of them graze their way over Caribbean reefs. */
public class AtlanticBlueTang extends WildFish
{
    public AtlanticBlueTang(EntityType<? extends AtlanticBlueTang> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_BLUE_TANG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_blue_tang.";
    }
}
