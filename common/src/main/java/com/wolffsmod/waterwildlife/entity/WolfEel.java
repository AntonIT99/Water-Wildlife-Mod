package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Wolf-eel, Pazifischer Seewolf, loup ocellé. Lies among rocks, a pair for years in the same den. */
public class WolfEel extends WildFish
{
    public WolfEel(EntityType<? extends WolfEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WOLF_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.wolf_eel.";
    }
}
