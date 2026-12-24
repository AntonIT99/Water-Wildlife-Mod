package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Stoplight parrotfish, Signal-Papageifisch, perroquet feu. The yellow spot at the gill cover of the males gave it its name. */
public class StoplightParrotfish extends WildFish
{
    public StoplightParrotfish(EntityType<? extends StoplightParrotfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STOPLIGHT_PARROTFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.stoplight_parrotfish.";
    }
}
